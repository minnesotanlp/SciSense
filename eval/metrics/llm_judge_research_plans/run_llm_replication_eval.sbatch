#!/bin/bash
#SBATCH --job-name=llm-repl-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

# Environment setup
export HOME=/lustre/fs0/scratch/jmooney
export XDG_CACHE_HOME=$HOME/.cache
export PIP_CACHE_DIR=$HOME/.cache/pip
export PYTHONUSERBASE=$HOME/.local

# HuggingFace cache
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME

export WANDB_MODE=disabled

# vLLM cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm

cd /home/jmooney/sciphi-prod
unset CUDA_VISIBLE_DEVICES

echo "Starting LLM-as-judge replication evaluation..."
echo "Using Qwen3-235B with 8-way tensor parallelism"
python -m eval.metrics.llm_judge_research_plans.llm_replication_evaluation "$@"
