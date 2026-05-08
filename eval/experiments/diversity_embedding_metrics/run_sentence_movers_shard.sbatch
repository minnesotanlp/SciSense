#!/bin/bash
#SBATCH --job-name=sentence-movers-shard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

set -euo pipefail

if [[ -z "${DIRECTORY_NAME:-}" ]]; then
  echo "DIRECTORY_NAME is required" >&2
  exit 1
fi

if [[ -z "${SHARD_INDEX:-}" ]]; then
  echo "SHARD_INDEX is required" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is required" >&2
  exit 1
fi

export HOME=/lustre/fs0/scratch/jmooney
export XDG_CACHE_HOME=$HOME/.cache
export PIP_CACHE_DIR=$HOME/.cache/pip
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_TOKEN
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export HF_HUB_TOKEN="$HF_TOKEN"
export WANDB_MODE=disabled
export TMPDIR=$HOME/tmp

BGE_M3_MODEL_PATH=/lustre/fs0/scratch/jmooney/hf_cache/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181

mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR"

cd /home/jmooney/sciphi-prod

python - <<'PY'
import importlib.util
import subprocess
import sys

required = ("torch", "transformers", "sentence_transformers", "scipy")
missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
if importlib.util.find_spec("ot") is None:
    missing.append("POT")
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "torch", "transformers", "sentence-transformers", "scipy", "POT"])
PY

python -m eval.experiments.diversity_embedding_metrics.compute_sentence_movers_similarity \
  --base-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs \
  --directory-name "$DIRECTORY_NAME" \
  --shard-index "$SHARD_INDEX" \
  --num-shards 2 \
  --output-jsonl "/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/embedding_metric_results/sms_shards/sentence_movers__${DIRECTORY_NAME}__shard${SHARD_INDEX}-of-2.jsonl" \
  --chunk-token-budget 256 \
  --embedding-model "$BGE_M3_MODEL_PATH" \
  --device cuda
