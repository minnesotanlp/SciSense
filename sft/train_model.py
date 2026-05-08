import os
import argparse
import yaml
import shutil
import re
from datetime import datetime
import socket

from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from lightning.pytorch.callbacks import Callback
from megatron.core.distributed import DistributedDataParallelConfig
import nemo_run as run
from nemo.collections import llm
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint as PTLModelCheckpoint
from nemo.lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint as NeMoModelCheckpoint



from research_data_module import ResearchPlanDataModule
from gemma3_4b import finetune_recipe as gemma3_4b_finetune_recipe
from gemma3_27b import finetune_recipe as gemma3_27b_finetune_recipe
from gemma3_patch import patch_gemma3_rotary_kwarg

# We have to patch the Gemma3 Attention module on each process to support the new Megatron-Core rotary API
# The current approach in the nemo library overrides the forward attention method without referencing `rotary_pos_cos_sin`
# Without this line, you get an error stating
#   TypeError: Gemma3SelfAttention.forward() got an unexpected keyword argument 'rotary_pos_cos_sin'
patch_gemma3_rotary_kwarg()

print("Imports complete", flush=True)


class DisableAllAutoCheckpointing(Callback):
    def __init__(self, allow_manual_paths_prefixes=None):
        # If you still want *your* manual saves, whitelist directories/prefixes
        self.allow_manual_paths_prefixes = tuple(allow_manual_paths_prefixes or [])

    def on_fit_start(self, trainer, pl_module):
        original = trainer.save_checkpoint

        def blocked_save_checkpoint(filepath, *args, **kwargs):
            # allow whitelisted manual saves (optional)
            fp = str(filepath)
            if self.allow_manual_paths_prefixes and fp.startswith(self.allow_manual_paths_prefixes):
                return original(filepath, *args, **kwargs)
            # otherwise no-op
            if trainer.is_global_zero:
                print(f"[DisableAllAutoCheckpointing] blocked save_checkpoint({fp})")
            return None

        trainer.save_checkpoint = blocked_save_checkpoint



# ============================================================
# NeMo-Run executor
# ============================================================
def local_executor_torchrun(nodes: int = 1, devices: int = 8) -> run.LocalExecutor:
    env_vars = {
        "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
        "NCCL_NVLS_ENABLE": "0",
        "NVTE_DP_AMAX_REDUCE_INTERVAL": "0",
        "NVTE_ASYNC_AMAX_REDUCTION": "1",
    }

    rdzv_id = int(os.environ.get("SLURM_JOB_ID", "1"))

    return run.LocalExecutor(
        ntasks_per_node=devices,
        launcher=run.Torchrun(rdzv_port=29500, rdzv_id=rdzv_id),
        env_vars=env_vars,
        nodes=nodes, 
    )

def expand_slurm_nodelist(nodelist: str):
    """
    Expands patterns like:
      gpu[001-002] -> ['gpu001', 'gpu002']
      node[3,5,7]  -> ['node3', 'node5', 'node7']
    """
    if "[" not in nodelist:
        return [nodelist]

    prefix, rest = nodelist.split("[", 1)
    rest = rest.rstrip("]")

    hosts = []
    for part in rest.split(","):
        if "-" in part:
            start, end = part.split("-")
            width = len(start)
            for i in range(int(start), int(end) + 1):
                hosts.append(f"{prefix}{str(i).zfill(width)}")
        else:
            hosts.append(prefix + part)
    return hosts

# Callback for model saving
class ThreeStepCheckpointCallback(Callback):
    def __init__(self, steps_to_save, dirpath, prefix="model"):
        self.steps_to_save = set(steps_to_save)
        self.dirpath = dirpath
        self.prefix = prefix

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step in self.steps_to_save:
            filename = f"{self.prefix}-step={step}.ckpt"
            path = os.path.join(self.dirpath, filename)
            trainer.save_checkpoint(path)

def add_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    parser.add_argument("--override", action="append", default=[])
    return parser

def apply_override(cfg, s):
    key, value = s.split("=")
    keys = key.split(".")
    for k in keys[:-1]:
        cfg = cfg[k]
    cfg[keys[-1]] = yaml.safe_load(value)

def get_nested(cfg, dotted_key, default=None):
    keys = dotted_key.split(".")
    for k in keys:
        if not isinstance(cfg, dict):
            return default
        cfg = cfg.get(k)
        if cfg is None:
            return default
    return cfg


def get_full_run_name(config):
    run_prepend_name = config['wandb']['run_prepend']
    run_fields = config['wandb'].get('run_fields', [])
    field_parts = []
    for field in run_fields:
        last_field_name = field.split('.')[-1]
        field_parts.append(last_field_name + "=" + str(get_nested(config, field, "N/A")))

    full_run_name = run_prepend_name + "_" + "_".join(field_parts)

    # Replace any '/' characters with '_' to ensure valid run names
    full_run_name = full_run_name.replace("/", "_")

    return full_run_name

def main():
    print("Main Starting", flush=True)
    # --------------------------------------------------------
    # Get information needed for distributed invocations of torchrun
    # --------------------------------------------------------
    if "SLURM_JOB_NODELIST" in os.environ:
        nodes = expand_slurm_nodelist(os.environ["SLURM_JOB_NODELIST"])
        master_addr = nodes[0]
    else:
        master_addr = socket.gethostname()

    master_port = 29500

    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)

    print("MASTER_ADDR =", master_addr)
    print("MASTER_PORT =", master_port)
    
    # --------------------------------------------------------
    # Add argparse arg for config file & for wandb api key 
    # --------------------------------------------------------
    parser = add_arguments()
    args = parser.parse_args()

    # Read in the config file
    config_path = args.config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Apply any overrides from command line
    # Useful for parameter sweeps
    for o in args.override:
        apply_override(config, o)

    project_name = config["wandb"]["wandb_project"]
    OUTPUT_DIR = config["dataset"]["root_path"] + "/sft_results/" + config["dataset"]["inference_run_name"]
    full_run_name = get_full_run_name(config)
    CKPT_DIR = OUTPUT_DIR + "/" + project_name
    os.makedirs(CKPT_DIR, exist_ok=True)
    run_dir = f"{CKPT_DIR}/{full_run_name}"

    save_models_dir = f"{run_dir}/saved_models"
    os.makedirs(save_models_dir, exist_ok=True)

    # Save a copy of the config file for this run at run_dir / config.yaml
    with open(f"{run_dir}/config.yaml", 'w') as f:
        yaml.dump(config, f)

    # Set wandb related environment variables
    os.environ["WANDB_ENTITY"] = config['wandb']['wandb_entity']
    os.environ["WANDB_PROJECT"] = config['wandb']['wandb_project']
    os.environ["WANDB_DIR"] = f"{run_dir}/wandb"

    #Check wandb api key is set
    if "WANDB_API_KEY" not in os.environ:
        raise ValueError("WANDB_API_KEY environment variable not set.")

    # --------------------------------------------------------
    # Finetuning recipe
    # --------------------------------------------------------
    RECIPE_MAP = {
        "google/gemma-3-1b-pt":  llm.gemma3_1b.finetune_recipe,
        "google/gemma-3-4b-pt":  gemma3_4b_finetune_recipe,
        "google/gemma-3-27b-pt": gemma3_27b_finetune_recipe,
        "Qwen/Qwen3-4B":         llm.qwen3_4b.finetune_recipe,
        "Qwen/Qwen3-32B":        llm.qwen3_32b.finetune_recipe,
        "Qwen/Qwen3-30B-A3B-Instruct-2507": llm.qwen3_30b_a3b.finetune_recipe,
        "Qwen/Qwen3-4B-Instruct-2507": llm.qwen3_4b.finetune_recipe,
        "google/gemma-3-4b-it":  gemma3_4b_finetune_recipe,
        "google/gemma-3-27b-it": gemma3_27b_finetune_recipe
    }

    model_name = config["model"]["model_name"]

    try:
        finetune_fn = RECIPE_MAP[model_name]
    except KeyError:
        raise ValueError(
            f"Unsupported model_name: {model_name}. "
            f"Valid options: {list(RECIPE_MAP.keys())}"
        )

    recipe = finetune_fn(
        name=full_run_name,
        dir=CKPT_DIR,
        num_nodes=config["train"]["nodes"],
        num_gpus_per_node=config["train"]["gpus"],
        peft_scheme=None,
        packed_sequence=False,
    )

    # ---- Long context ----
    recipe.model.config.seq_length = config["train"]["max_seq_length"]

    # ---- Strategy ----
    strategy = recipe.trainer.strategy
    strategy.tensor_model_parallel_size = config["train"]["tp"]
    strategy.pipeline_model_parallel_size = config["train"]["pp"]
    strategy.context_parallel_size = config["train"]["cp"]
    strategy.sequence_parallel = config["train"]["cp"] > 1
    if model_name == "Qwen/Qwen3-30B-A3B-Instruct-2507":
        strategy.sequence_parallel = True
    
    sharding_level = config["train"]["sharding_level"]
    strategy.ddp = run.Config(
        DistributedDataParallelConfig,
        use_distributed_optimizer = sharding_level > 0,
        overlap_grad_reduce = sharding_level > 1,
        overlap_param_gather = sharding_level > 2,
    )

    # ---- Trainer ----
    # TODO: Update this to accomodate epochs
    # There is a poorly documented bug whereby the nemo learning rate scheduler breaks when using epochs
    # As such - we are forced to using steps for now
    recipe.trainer.max_steps = config["train"]["steps"]
    recipe.trainer.max_epochs = None
    # FOR now, we turn off any checking of validation for the sake of saving time
    # TODO: Align this to the end of a single epoch
    # Due to similiar bugs above
    recipe.trainer.val_check_interval = config["train"]["validation_steps"]
    
    
    recipe.trainer.log_every_n_steps = 10
    recipe.trainer.accumulate_grad_batches = config["train"]["gas"]

    recipe.trainer.num_sanity_val_steps = 0

    # ---- Model ----
    recipe.model.config.calculate_per_token_loss = config["train"]["calculate_per_token_loss"]


    # ---- Checkpointing ----
    total_steps = config["train"]["steps"]

    steps_to_save = [
        2,
        total_steps // 3,
        (2 * total_steps) // 3,
        total_steps,
    ]

    if config["train"]["checkpoint_model"]:
        recipe.trainer.callbacks.append(
            run.Config(
                ThreeStepCheckpointCallback,
                steps_to_save=steps_to_save,
                dirpath=save_models_dir,
                prefix="model",
            )
        )


    total_gpus = config["train"]["nodes"] * config["train"]["gpus"]
    non_dp_parallelism = config["train"]["tp"] * config["train"]["pp"] * config["train"]["cp"]
    dp_size = total_gpus // non_dp_parallelism
    global_batch_size = config["train"]["micro_batch_size"] * dp_size * config["train"]["gas"]

    print(f"Global batch size: {global_batch_size}", flush=True)


    recipe.data = run.Config(
        ResearchPlanDataModule,
        tokenizer_name=config["model"]["model_name"],
        seq_length=recipe.model.config.seq_length,
        micro_batch_size=config["train"]["micro_batch_size"],
        global_batch_size=global_batch_size,
        num_workers=8,
        pin_memory=True,
        trust_remote_code=True,
        dataset_kwargs=config["dataset"],
        save_dir=run_dir
    )

    recipe.log.wandb = run.Config(
        WandbLogger,
        save_dir = f"{run_dir}/wandb",
        project=config['wandb']['wandb_project'],
        entity=config['wandb']['wandb_entity'],
        name=full_run_name,
        config={
            "model": config["model"]["model_name"],
            "seq_length": recipe.model.config.seq_length,
            "cp_size": recipe.trainer.strategy.context_parallel_size,
        },
    )

    # allow your manual saves in save_models_dir, block everything else
    recipe.trainer.callbacks.append(
        run.Config(DisableAllAutoCheckpointing, allow_manual_paths_prefixes=[save_models_dir])
    )

    recipe.log.tensorboard = run.Config(
        TensorBoardLogger,
        save_dir = f"{run_dir}/tb_logs",
    )

    executor = local_executor_torchrun(nodes=config["train"]["nodes"], devices=config["train"]["gpus"])

    cur_time = str(datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3])
    run.run(recipe, executor=executor, name=str(cur_time))


    # -----------------------------------------------------------
    # Delete Nemo Saved checkpoints
    # -----------------------------------------------------------
    date_dir_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")

    date_dirs = []

    for name in os.listdir(run_dir):
        full_path = os.path.join(run_dir, name)
        if os.path.isdir(full_path) and date_dir_pattern.match(name):
            date_dirs.append(full_path)

    if not date_dirs:
        print("No datestamped directories found.")
    else:
        for d in date_dirs:
            print(f"Deleting: {d}")
            # Try-Except to avoid accidental errors here
            try:
                shutil.rmtree(d)
            except Exception as e:
                print(f"Error deleting directory {d}: {e}")



if __name__ == "__main__":
    main()