#!/bin/bash
#SBATCH -N 7
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --job-name=sft_eval
#SBATCH --time=7-00:00:00
#SBATCH --exclusive
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/generation/logs/%x-%j.out

# -----------------------------
# Model + Runtime Configuration
# -----------------------------
# Replace MODEL with the full local path to the snapshot folder.
# You can find the snapshot subdir name with:
#   ls /lustre/fs0/scratch/jmooney/hf_cache/hub/models--Qwen--Qwen3-235B-A22B-Instruct-2507/snapshots/
MODEL="/lustre/fs0/scratch/jmooney/hf_cache/hub/models--Qwen--Qwen3-235B-A22B-Instruct-2507/snapshots/ac9c66cc9b46af7306746a9250f23d47083d689e"
PORT=8000
GPUMEM=0.90
IMAGE="/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+vllm+25.09-py3.sqsh"

echo "Launching vLLM servers across $SLURM_JOB_NUM_NODES nodes..."
echo "Using model path: $MODEL"

srun \
  -N 7 \
  --ntasks-per-node=1 \
  --gpus-per-node=8 \
  --cpus-per-task=32 \
  --exclusive \
  --container-image=$IMAGE \
  --container-mounts=/lustre/fs0/scratch/jmooney/hf_cache:/root/.cache/huggingface,/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney \
  --container-remap-root \
  --container-writable \
  --container-name=vllm-container-oss \
  --container-workdir=/root \
  bash -c "
    NODE=\$(hostname)
    echo 'Starting vLLM server on' \$NODE:$PORT

    # Force fully offline mode (no network calls to HF)
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export HF_HOME=/root/.cache/huggingface

    python -m vllm.entrypoints.openai.api_server \
        --model $MODEL \
        --port $PORT \
        --host 0.0.0.0 \
        --tensor-parallel-size 8 \
        --gpu-memory-utilization $GPUMEM \
        --max-model-len 131072 \
        --disable-log-requests
  "

