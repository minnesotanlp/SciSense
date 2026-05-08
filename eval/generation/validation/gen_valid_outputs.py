#!/usr/bin/env python3
from pathlib import Path
import yaml
import argparse

from transformers import AutoTokenizer
from sft.data_loader import ResearchPlanDataset

# vLLM engine-level APIs
from vllm import SamplingParams
from vllm.engine.llm_engine import LLMEngine
try:
    # vLLM versions differ slightly in where EngineArgs lives
    from vllm.engine.arg_utils import EngineArgs
except Exception:
    from vllm import EngineArgs  # fallback for some versions

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

model_mapping = {
    # Models without any training
    0: ("Q4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    1: ("Q303-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    2: ("G4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/config.yaml"),
    3: ("G27-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/config.yaml"),

    # Models trained on both
    4: ("Q4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    5: ("Q303-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/config.yaml"),
    6: ("G4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=True/config.yaml"), 
    7: ("G27-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/config.yaml"),
    8: ("Q4-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=True/config.yaml"),
    9: ("Q32-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=True/config.yaml"),

    # Models trained on inference only
    10: ("Q4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=False/config.yaml"),
    11: ("Q303-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=False/config.yaml"),
    12: ("G4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=False/config.yaml"),
    13: ("G27-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=False/config.yaml"),
    14: ("Q4-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=False/config.yaml"),
    15: ("Q32-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=False/config.yaml"),

    # Models trained on target only
    16: ("Q4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=False_scan_target=True/config.yaml"),
    17: ("Q303-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=False_scan_target=True/config.yaml"),
    18: ("G4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/config.yaml"),
    19: ("G27-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=False_scan_target=True/config.yaml"),
    20: ("Q4-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=False_scan_target=True/config.yaml"),
    21: ("Q32-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=False_scan_target=True/config.yaml")
}


# ---------------------------------------------------------------------
def get_paths(model_idx: int):
    # For the given model index, return paths for both validation datasets.
    if model_idx not in model_mapping:
        raise ValueError(f"Invalid model_idx {model_idx}. Must be one of {list(model_mapping.keys())}.")

    model_name, config_path = model_mapping[model_idx]

    model_path = Path(
        "/lustre/fs0/scratch/shared/final_model_checkpoints/" + model_name
    )

    # Return paths to both validation pkl files
    val_datasets_dir = Path("/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets")
    pkl_dataset_paths = {
        "target": val_datasets_dir / "val_target.pkl",
        "infer": val_datasets_dir / "val_infer.pkl",
    }

    out_dir = Path(
        "/lustre/fs0/scratch/jmooney/sciphi-data/eval/final_example_outputs/" + model_name
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    return model_path, config_path, pkl_dataset_paths, out_dir
def load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def get_source_id(ex, fallback: int) -> str:
    return str(getattr(ex, "source_id", getattr(ex, "s2orc_id", fallback)))


def apply_chat_template(tokenizer, prompt_text: str) -> str:
    """
    Apply chat template to a prompt, matching SFT training format.

    This wraps the prompt in the chat format the model was trained with:
    <|im_start|>user
    {prompt}<|im_end|>
    <|im_start|>assistant

    Args:
        tokenizer: HuggingFace tokenizer with chat_template support
        prompt_text: The raw user prompt text

    Returns:
        Formatted prompt string ready for generation
    """
    messages = [{"role": "user", "content": prompt_text}]

    # Apply chat template with generation prompt (assistant header)
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    return formatted

# ---------------------------------------------------------------------
def main():
    # Parse arg for a single int
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_idx", type=int, default=0, help="Index of the model to use from model_mapping.")
    args = parser.parse_args()

    model_path, config_path, pkl_dataset_paths, out_dir = get_paths(args.model_idx)

    cfg = load_yaml(config_path)
    tokenizer_name = cfg["model"]["model_name"]

    # Load tokenizer for chat template application
    # This must match how SFT training formatted the data
    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=True,
    )

    # Sampling params (tune as desired)
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=1024*8,
    )

    # Engine args (key knobs: tensor_parallel_size, max_model_len, gpu_memory_utilization)
    engine_args = EngineArgs(
        model=str(model_path),
        tokenizer=tokenizer_name,
        trust_remote_code=True,
        tensor_parallel_size=8,
        gpu_memory_utilization=0.95,
        max_model_len=1024*32,  # set to your deployed context limit
        # enforce_eager=True,  # sometimes useful for debugging
    )

    print("Initializing vLLM LLMEngine...")
    engine = LLMEngine.from_engine_args(engine_args)

    # Process both validation datasets (target and infer)
    for dataset_type, pkl_path in pkl_dataset_paths.items():
        print(f"\n{'='*60}")
        print(f"Processing {dataset_type} dataset: {pkl_path}")
        print(f"{'='*60}")

        dataset_kwargs = dict(cfg["dataset"])
        dataset_kwargs["load_file"] = str(pkl_path)

        print("Loading dataset via real ResearchPlanDataset...")
        dataset = ResearchPlanDataset(**dataset_kwargs)
        print(f"Dataset size: {len(dataset)}")

        # Offline "batched async" loop: keep N requests in flight.
        max_inflight = 64  # increase until GPU is saturated
        next_idx = 0
        inflight = {}  # request_id -> metadata

        # Pre-save all ground truths once (optional, but matches your requirement)
        print(f"Writing ground truth files for {dataset_type}...")
        for i in range(len(dataset)):
            ex = dataset[i]
            sid = get_source_id(ex, i)
            save_text(out_dir / f"ground_truth_{sid}_{dataset_type}.txt", ex.research_plan)
            save_text(out_dir / f"input_{sid}_{dataset_type}.txt", ex.prompt_text)

        print(f"Submitting + stepping for {dataset_type}...")
        finished = 0
        total = len(dataset)

        # Prime the engine with initial inflight requests
        while next_idx < total and len(inflight) < max_inflight:
            ex = dataset[next_idx]
            sid = get_source_id(ex, next_idx)
            req_id = f"{dataset_type}_{next_idx}"  # stable + unique per dataset
            # Apply chat template to match SFT training format
            formatted_prompt = apply_chat_template(tokenizer, ex.prompt_text)
            engine.add_request(req_id, formatted_prompt, sampling_params)
            inflight[req_id] = {"source_id": sid, "dataset_type": dataset_type}
            next_idx += 1

        # Drive the scheduler until all requests complete
        while inflight:
            request_outputs = engine.step()  # processes whatever is currently queued/inflight

            for out in request_outputs:
                if not out.finished:
                    continue

                req_id = out.request_id
                sid = inflight[req_id]["source_id"]
                dtype = inflight[req_id]["dataset_type"]

                # vLLM RequestOutput typically has .outputs list with generated text
                gen_text = out.outputs[0].text if out.outputs else ""

                save_text(out_dir / f"generation_{sid}_{dtype}.txt", gen_text)

                inflight.pop(req_id, None)
                finished += 1

                # Refill inflight
                if next_idx < total:
                    ex = dataset[next_idx]
                    sid2 = get_source_id(ex, next_idx)
                    req_id2 = f"{dataset_type}_{next_idx}"
                    # Apply chat template to match SFT training format
                    formatted_prompt2 = apply_chat_template(tokenizer, ex.prompt_text)
                    engine.add_request(req_id2, formatted_prompt2, sampling_params)
                    inflight[req_id2] = {"source_id": sid2, "dataset_type": dataset_type}
                    next_idx += 1

                if finished % 10 == 0 or finished == total:
                    print(f"[{dataset_type}] [{finished}/{total}] done")

        print(f"Completed {dataset_type} dataset.")

    print("\nAll generations complete.")

if __name__ == "__main__":
    main()
