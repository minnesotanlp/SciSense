#!/bin/bash
#SBATCH --job-name=diversity-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=4:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export WANDB_MODE=disabled

export HOME=/lustre/fs0/scratch/jmooney
export XDG_CACHE_HOME=$HOME/.cache
export PIP_CACHE_DIR=$HOME/.cache/pip
export PYTHONUSERBASE=$HOME/.local

export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME

: "${HF_TOKEN:?Set HF_TOKEN in the job environment}"

cd /home/jmooney/sciphi-prod
python -m eval.metrics.output_diversity.output_diversity
