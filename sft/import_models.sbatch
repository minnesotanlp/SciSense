#!/bin/bash
#SBATCH --job-name=models-import
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney

export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export WANDB_MODE=disabled
export HF_TOKEN=""

export NEMO_CACHE_DIR=/lustre/fs0/scratch/jmooney/nemo_cache
export NEMO_MODEL_DIR=/lustre/fs0/scratch/jmooney/nemo_models

cd /home/jmooney/sciphi-prod/sft
python import_models.py
