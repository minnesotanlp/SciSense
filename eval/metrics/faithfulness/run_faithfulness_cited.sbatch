#!/bin/bash
#SBATCH --job-name=faith-cited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --exclusive
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/logs/%x-%j.out

#SBATCH --container-image=nvcr.io/nvidia/pytorch:25.01-py3
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

# Environment setup
export HOME=/lustre/fs0/scratch/jmooney
export XDG_CACHE_HOME=$HOME/.cache
export PIP_CACHE_DIR=$HOME/.cache/pip
export PYTHONUSERBASE=$HOME/.local

# HuggingFace cache (for sentence-transformers model downloads)
export HF_HOME=$HOME/hf_cache
export SENTENCE_TRANSFORMERS_HOME=$HOME/hf_cache/sentence_transformers
# Avoid file lock contention on shared filesystem
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TOKENIZERS_PARALLELISM=false

export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

# Install sentence-transformers if not present
pip install --user sentence-transformers --quiet 2>/dev/null || true

cd /home/jmooney/sciphi-prod
unset CUDA_VISIBLE_DEVICES

echo "Starting faithfulness evaluation (cited papers comparison)..."
echo "Note: This script loads a ~5GB citation graph - memory usage will be high"
python -u -m eval.metrics.faithfulness.faithfulness_novelty_cited "$@"
