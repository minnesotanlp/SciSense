#!/bin/bash
#SBATCH --job-name=model-sft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --exclusive
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/logs/%x-%j.out

set -euo pipefail

# Load slurm module (now running on host)
module load slurm

# Set up master node
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$((SLURM_NNODES * SLURM_GPUS_PER_NODE))

export HOME=/lustre/fs0/scratch/jmooney/
export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export NEMO_CACHE_DIR=/lustre/fs0/scratch/jmooney/.cache/nemo
export NEMO_MODEL_DIR=/lustre/fs0/scratch/jmooney/.cache/nemo/models
export NCCL_DEBUG=WARN
export CUDA_DEVICE_MAX_CONNECTIONS=1
export WANDB_API_KEY=cc3c142aeddac11ce7e07fc603f12641edc5aa29

# Now use srun to launch inside container
srun --nodes=$SLURM_NNODES --ntasks-per-node=1 \
     --export=ALL,NEMO_CACHE_DIR,NEMO_MODEL_DIR,HF_HOME,HOME \
     --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh \
     --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney \
     bash -c 'export HOME=/lustre/fs0/scratch/jmooney && cd /home/jmooney/sciphi-prod/sft && python train_model.py "$@"' -- "$@"