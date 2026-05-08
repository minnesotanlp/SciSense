# Sensemaking Pipeline

This directory contains a high-throughput research sensemaking pipeline for S2ORC
papers. It loads start paper IDs, builds local citation neighborhoods, generates
per-paper analysis notes, and writes target/inferred research plans using an
OpenAI-compatible vLLM completions endpoint.

The default configuration is written for a DGX/Slurm environment with S2ORC data,
hash tables, a downloaded model snapshot, and writable scratch/output paths under
`/lustre/fs0/scratch/jmooney`. The included `run_vllm_multi.sbatch` is a Slurm
launch script for the vLLM backend servers.

## Prerequisites

- Python 3.13. The repository includes `.python-version` with `3.13`, and
  `pyproject.toml` requires `>=3.13`.
- `uv` for installing from `pylock.toml`.
- S2ORC paper data available on disk.
- A downloaded Hugging Face model snapshot that vLLM can serve.
- GPU access for vLLM. The checked-in Slurm script assumes NVIDIA GPUs.
- Slurm plus container support if using `run_vllm_multi.sbatch`.

The current runtime imports also use `aiohttp`, `quart`, and `tqdm`. If those are
not already present in your environment, install them after syncing the lock file.

## Data And Model Requirements

`config.yaml` currently points at DGX scratch paths:

- `dataset_path`: root of the S2ORC JSON corpus.
- `hash_path`: JSON map from S2ORC paper ID to corpus file location, for example
  `s2orc_to_file.json`.
- `cited_by_map_path`: JSON map from paper ID to citing paper IDs, for example
  `cited_by_map.json`.
- `paper_ids`: JSON list of starting paper IDs to process. The checked-in example
  is `starting_indices.json`.
- `prompt_templates_dir`: directory containing prompt templates.
- `prompts.model`: full local model snapshot path. The checked-in config uses a
  Qwen3 235B snapshot path.
- `export.root` and `export.job_name`: writable output location.

When `dgx: true`, `src/sensemaking/data_formatter.py` assumes S2ORC files live
under `/lustre/fs0/scratch/jmooney/sciphi-data/s2orc`. For another machine, either
keep paths compatible with that layout, set `dgx: false` and provide the expected
`/space2` layout, or adjust the data-root logic before running.

If `cited_by_map.json` does not exist, build it before the main run. The helper
`src/sensemaking/create_cited_by.py` can generate it, but its defaults are also
cluster-specific and should be checked before launching a large job.

## Python Setup

From this directory:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
uv pip sync pylock.toml
uv pip install -e .
uv pip install aiohttp quart tqdm
```

`pylock.toml` was generated from `pyproject.toml`. The final install line covers
imports used by the router and helper scripts that are not listed in the project
dependencies today.

## Configure The Run

Review `config.yaml` before starting any servers:

- `prompts.model`: must match the model path served by vLLM.
- `prompts.port`: router port used by the pipeline. The default is `9001`.
- `max_concurrent_connections`: number of concurrent pipeline workers and maximum
  in-flight LLM requests. Start conservatively when changing hardware.
- `max_research_plans`: stop limit for generated plans in one run. Use a small
  number for smoke tests.
- `network.max_depth` and `network.max_papers_per_level`: citation neighborhood
  bounds.
- `citation_direction`: one of `forward`, `backward`, or `both`.
- `export.root` and `export.job_name`: output root and run subdirectory.

The supported entrypoint is:

```bash
python main.py --config config.yaml
```

## Start vLLM Backends With Slurm

The included `run_vllm_multi.sbatch` starts one vLLM OpenAI API server per Slurm
node on port `8000`.

Edit these values before submitting:

- `#SBATCH -N`, `srun -N`: number of nodes.
- `#SBATCH --gpus-per-node`: GPUs available on each node.
- `--tensor-parallel-size`: GPUs used by each vLLM server process.
- `MODEL`: full local path to the downloaded model snapshot.
- `IMAGE`: container image containing vLLM.
- `--container-mounts`: mount the model cache, data, output, and home paths needed
  by the job.
- `#SBATCH --output`: writable Slurm log directory.

Submit the backend job:

```bash
sbatch run_vllm_multi.sbatch
```

Common GPU layouts:

- One GPU total: set `#SBATCH -N 1`, `--gpus-per-node=1`, `srun -N 1`, and
  `--tensor-parallel-size 1`.
- One 8-GPU node: set `#SBATCH -N 1`, `--gpus-per-node=8`, `srun -N 1`, and
  `--tensor-parallel-size 8`.
- Multiple 8-GPU nodes: keep one vLLM server per node, usually with
  `--tensor-parallel-size 8`; the router should list every backend node.

The checked-in script uses offline Hugging Face mode:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

That means the model must already be downloaded into the mounted Hugging Face
cache before the Slurm job starts.

## Start The Router

`vllm_router.py` exposes OpenAI-compatible routes and round-robins requests to
backend vLLM servers:

- Router endpoint: `http://<router-host>:9001/v1`
- Backend template: `http://gpuXXX:8000/v1`
- Supported routes: `/v1/completions` and `/v1/chat/completions`

For one backend on `gpu001`:

```bash
python vllm_router.py --port 9001 --servers 1
```

For several backends:

```bash
python vllm_router.py --port 9001 --servers 1 2 3 4
```

The pipeline's async client currently defaults to router host `gpu001` and reads
the router port from `config.yaml`. Run the router on `gpu001`, provide a matching
hostname alias, use SSH forwarding, or adjust `AsyncLLMClient` if your router is
elsewhere.

The router writes server logs to a hard-coded path under:

```text
/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/server_logging
```

Create that directory or update `LOG_DIR` in `vllm_router.py` before running.

## Run The Pipeline

Start components in this order:

1. vLLM backend servers.
2. `vllm_router.py`.
3. The sensemaking pipeline.

Run the pipeline:

```bash
python main.py --config config.yaml
```

Outputs are written below:

```text
<export.root>/<export.job_name>/
```

The current pipeline writes citation network JSON under `network/`, Obsidian-style
paper notes under `obsidian/`, research plans under mode-specific research-plan
directories, client logs under `client_logging/`, and a config snapshot with git
metadata as `config_with_git.json`.

The pipeline skips papers whose research-plan outputs already exist, so reruns can
resume from existing output directories.

## Smoke Tests And Monitoring

After the router is running, send one benchmark request:

```bash
python speedup_tests/concurrent_vllm.py 1 9001 -k 1
```

Analyze recent client and server logs:

```bash
python analyze_logs.py --minutes 30
```

If your logs are not in the default DGX paths, pass explicit directories:

```bash
python analyze_logs.py \
  --client-log-dir /path/to/client_logging \
  --server-log-dir /path/to/server_logging \
  --minutes 30
```

## Running Without Slurm

Slurm is not required by the Python pipeline itself. It is only used by the
included backend launch script. To run without Slurm, provide your own vLLM
environment and start the backend server manually.

For a single local GPU:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/model/snapshot \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 131072 \
  --disable-log-requests
```

For one local multi-GPU model instance, set `--tensor-parallel-size` to the number
of GPUs assigned to that vLLM process.

The checked-in router assumes backends are named `gpu001`, `gpu002`, and so on. On
a non-Slurm machine, use one of these approaches:

- Add a hostname alias such as `gpu001` pointing to the machine running vLLM.
- Forward `gpu001:8000` to your local vLLM server with SSH or cluster networking.
- Change `SERVER_TEMPLATE` in `vllm_router.py` to match your host and port layout.
- If you do not need routing, adjust `AsyncLLMClient` to call the vLLM server
  directly instead of the router.

Also update `config.yaml` paths away from `/lustre` and ensure output/log
directories are writable on the local machine.

## Troubleshooting

- `FileNotFoundError` for S2ORC files usually means `dataset_path`, `hash_path`,
  or the `dgx` path mode does not match the on-disk corpus layout.
- HTTP 503 from the router means no configured backend responded.
- vLLM startup failures usually indicate an incorrect model snapshot path,
  insufficient GPU memory, or an incompatible `--tensor-parallel-size`.
- Empty or missing research-plan output often means the pipeline could not reach
  the router host/port configured in `config.yaml`.
