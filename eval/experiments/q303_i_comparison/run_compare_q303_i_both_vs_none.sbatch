#!/bin/bash
#SBATCH --job-name=q303i-both-vs-none
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export WANDB_MODE=disabled

cd /home/jmooney/sciphi-prod

python -m eval.experiments.q303_i_comparison.compare_q303_i_both_vs_none --base-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs
