# Supervised Fine-Tuning Pipeline

This directory contains the SciPhi supervised fine-tuning (SFT) workflow for
models imported into NVIDIA NeMo/Megatron format. The normal pipeline is:

1. Import base models from Hugging Face into the local NeMo model cache.
2. Submit SFT jobs with the scripts in `batch_jobs/`, especially
   `batch_jobs/model_variation.sh`.

The provided launch scripts are written for Slurm and the local DGX/Lustre
layout. If you run elsewhere, update paths, mounts, cache directories, and
secrets before launching jobs.

## Prerequisites

The Slurm workflow assumes:

- Access to a GPU Slurm cluster with `sbatch` and `srun`.
- The NVIDIA NeMo container referenced by the `.sbatch` files, or an equivalent
  Python environment with NeMo, Megatron, Lightning, Transformers, PyTorch, and
  the local `sensemaking` package available.
- Hugging Face access for any gated source models and a valid Hugging Face
  token configured outside the repository.
- A Weights & Biases API key available as `WANDB_API_KEY` for training runs.
- Shared storage for Hugging Face, NeMo, model checkpoints, logs, and data.

Training data is loaded by `ResearchPlanDataset` in `data_loader.py`. For a
configuration with:

```yaml
dataset:
  root_path: /path/to/sciphi-data
  inference_run_name: Qwen235B_outputs_large_run
```

the dataset expects these files under `root_path`:

```text
hash_tables/s2orc_to_file.json
outputs/{inference_run_name}/inferred_research_plan/
outputs/{inference_run_name}/research_plan/
outputs/{inference_run_name}/network/
```

The plan directories are scanned for markdown research plans, the network
directory supplies citation graphs, and `s2orc_to_file.json` maps paper ids to
the source S2ORC text loaded through `sensemaking.data_formatter.S2orcReader`.
Set `dataset.scan_inferred` and `dataset.scan_target` to choose whether inferred
plans, target plans, or both are included.

## 1. Import Base Models

Import models before SFT so NeMo can resume from local checkpoints instead of
directly from Hugging Face:

```bash
sbatch import_models.sbatch
```

`import_models.sbatch` runs `import_models.py` inside the configured NeMo
container. The script currently imports these Hugging Face models into NeMo
checkpoint directories:

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen3-30B-A3B-Instruct-2507`
- `openai/gpt-oss-20b`
- `google/gemma-3-4b-it`
- `google/gemma-3-27b-it`

Before running this job on a new system, edit `import_models.sbatch` and
`import_models.py` for your environment:

- Replace hardcoded `/home/jmooney` and `/lustre/fs0/scratch/jmooney` paths.
- Set `HF_HOME`, `NEMO_CACHE_DIR`, and `NEMO_MODEL_DIR` to shared locations.
- Provide `HF_TOKEN` through your scheduler or shell environment rather than
  committing secrets.
- Confirm the output paths match the model names used later in SFT configs.

## 2. Run SFT Jobs

The main training entrypoint is `train_model.py`. In normal cluster usage it is
launched through `train_model_srun.sbatch`, which sets distributed environment
variables, starts the same NeMo container with `srun`, and forwards command-line
arguments to `train_model.py`.

To run the primary model sweep:

```bash
cd batch_jobs
bash model_variation.sh
```

`model_variation.sh` submits jobs against `configs/model_variation.yaml`. It
sweeps the `dataset.scan_inferred` and `dataset.scan_target` combinations,
skips the case where both are false, adjusts train/validation step counts for
smaller datasets, and launches Qwen/Gemma model variants with appropriate
tensor, pipeline, node, and sharding overrides.

For a single SFT job, call the Slurm wrapper directly:

```bash
sbatch train_model_srun.sbatch \
  --config /home/jmooney/sciphi-prod/sft/configs/model_variation.yaml \
  --override model.model_name=Qwen/Qwen3-4B \
  --override dataset.scan_inferred=true \
  --override dataset.scan_target=true \
  --override train.steps=50000 \
  --override train.validation_steps=37500
```

For multi-node jobs, pass Slurm's node count and keep the config override in
sync:

```bash
sbatch --nodes=4 train_model_srun.sbatch \
  --config /home/jmooney/sciphi-prod/sft/configs/model_variation.yaml \
  --override model.model_name=Qwen/Qwen3-32B \
  --override train.nodes=4 \
  --override train.tp=8 \
  --override train.pp=4 \
  --override train.sharding_level=3
```

Important configuration fields:

- `model.model_name`: selects the NeMo fine-tuning recipe in `train_model.py`.
- `dataset.root_path`: root directory for data and SFT outputs.
- `dataset.inference_run_name`: subdirectory under `outputs/` containing plans
  and citation networks.
- `dataset.scan_inferred` / `dataset.scan_target`: include inferred plans,
  target plans, or both.
- `dataset.character_budget`: approximate character budget for each formatted
  training example.
- `dataset.max_citations`: maximum cited papers included in the prompt.
- `train.gpus` / `train.nodes`: GPU count per node and node count.
- `train.tp`, `train.pp`, `train.cp`: tensor, pipeline, and context
  parallelism.
- `train.sharding_level`: distributed optimizer/sharding level, where `0` means
  no sharding and `3` enables optimizer, gradient, and parameter sharding.
- `train.micro_batch_size` and `train.gas`: micro-batch size and gradient
  accumulation steps. `train_model.py` computes global batch size from these
  values and the data-parallel size.
- `train.steps` and `train.validation_steps`: total training steps and
  validation interval.
- `train.checkpoint_model`: whether to save manual checkpoints in
  `saved_models/`.

## Running Without Slurm

The code can be run without Slurm for local single-node experiments if you
provide the same environment that the Slurm scripts normally set up. At minimum,
you need GPU access, the NeMo/Megatron dependencies, the local `sensemaking`
dependency, imported model checkpoints or valid model cache paths, data access,
and these environment variables:

```bash
export WANDB_API_KEY=...
export HF_HOME=/path/to/hf_cache
export NEMO_CACHE_DIR=/path/to/nemo_cache
export NEMO_MODEL_DIR=/path/to/nemo_models
export MASTER_ADDR=localhost
export MASTER_PORT=29500
```

Then run `train_model.py` directly:

```bash
python train_model.py \
  --config configs/model_variation.yaml \
  --override train.nodes=1 \
  --override train.gpus=1 \
  --override train.tp=1 \
  --override train.pp=1 \
  --override train.cp=1 \
  --override train.sharding_level=0
```

For more than one local GPU, set `train.gpus` and the parallelism values so that
`train.tp * train.pp * train.cp` does not exceed the number of GPUs. Multi-node
non-Slurm execution is not covered by these scripts; reproduce the rendezvous,
host discovery, container launch, and distributed environment setup from
`train_model_srun.sbatch` if you need that mode.

## Outputs

Each run writes under:

```text
{dataset.root_path}/sft_results/{dataset.inference_run_name}/{wandb.wandb_project}/{full_run_name}/
```

`full_run_name` is built from `wandb.run_prepend` and the fields listed in
`wandb.run_fields`, with slashes replaced by underscores.

Key artifacts include:

- `config.yaml`: the exact config after command-line overrides.
- `train_dataset.pkl` and `val_dataset.pkl`: saved train/validation split
  entries for reproducibility.
- `wandb/` and `tb_logs/`: Weights & Biases and TensorBoard logs.
- `saved_models/`: manual checkpoints when `train.checkpoint_model` is true.

`train_model.py` also removes NeMo date-stamped run directories after training
when possible, leaving the manual checkpoint directory and logs as the primary
outputs.

## Other Scripts

- `train_model.py`: builds the NeMo fine-tuning recipe, applies config
  overrides, configures distributed strategy, logging, data, and checkpointing,
  then launches the run with `nemo_run`.
- `data_loader.py`: scans generated research-plan outputs, citation networks,
  and S2ORC source text to build prompt/response examples.
- `research_data_module.py`: applies tokenizer chat templates, masks prompt
  tokens from the loss, pads batches, and creates train/validation splits.
- `gemma3_4b.py` and `gemma3_27b.py`: local Gemma 3 NeMo recipe definitions.
- `gemma3_patch.py`: compatibility patch for Gemma 3 attention arguments in the
  current NeMo/Megatron stack.
- `configs/*.yaml`: experiment defaults for model variation, instruction-model
  variation, checkpoint testing, sharding, parallelism, and budget/citation
  sweeps.
- `batch_jobs/instruct_variation.sh`: current-style batch sweep for instruct
  models using `train_model_srun.sbatch`.
- `batch_jobs/budget_citations.sh`, `batch_jobs/parallel_configs.sh`,
  `batch_jobs/sharding.sh`, and `batch_jobs/checkpoint_tests.sh`: older
  experiment templates. Some still reference obsolete wrappers such as
  `train_qwen3.sbatch` or `train_model.sbatch`; update them to
  `train_model_srun.sbatch` before use.
