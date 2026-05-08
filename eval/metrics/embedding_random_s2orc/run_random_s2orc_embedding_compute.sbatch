#!/bin/bash
#SBATCH --job-name=random-s2orc-embed-compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_random_s2orc_outputs/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export WANDB_MODE=disabled

mkdir -p /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_random_s2orc_outputs/logs

cd /home/jmooney/sciphi-prod

python -m eval.metrics.embedding_random_s2orc.compute_random_s2orc_embedding_metrics "$@"
