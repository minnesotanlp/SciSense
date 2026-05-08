#!/bin/bash
#SBATCH --job-name=eval-random-s2orc-diversity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=12:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_random_s2orc_outputs/logs/%x-%j.out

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
export WANDB_MODE=disabled

export NEMO_CACHE_DIR=/lustre/fs0/scratch/jmooney/nemo_cache
export NEMO_MODEL_DIR=/lustre/fs0/scratch/jmooney/nemo_models

export VLLM_CACHE_ROOT=$HOME/.cache/vllm

: "${HF_TOKEN:?Set HF_TOKEN in the job environment}"

mkdir -p /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_random_s2orc_outputs/logs

cd /home/jmooney/sciphi-prod
unset CUDA_VISIBLE_DEVICES
python -m eval.generation.diversity_random_s2orc.gen_random_s2orc_diversity_outputs "$@"
