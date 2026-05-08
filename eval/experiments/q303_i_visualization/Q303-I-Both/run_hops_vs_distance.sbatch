#!/bin/bash
#SBATCH --job-name=hops-dist
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/Q303-I-Both/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export WANDB_MODE=disabled

cd /home/jmooney/sciphi-prod

python /home/jmooney/sciphi-prod/eval/experiments/q303_i_visualization/Q303-I-Both/plot_hops_vs_distance.py --input-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/Q303-I-Both
