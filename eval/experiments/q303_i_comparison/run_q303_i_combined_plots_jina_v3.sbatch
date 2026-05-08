#!/bin/bash
#SBATCH --job-name=q303i-jina-v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/Q303-I-Both/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HF_HOME=/lustre/fs0/scratch/jmooney/hf_cache
export WANDB_MODE=disabled

cd /home/jmooney/sciphi-prod

python -m eval.experiments.q303_i_comparison.generate_q303_i_combined_plots --base-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs \
  --model-name jinaai/jina-embeddings-v3 \
  --max-tokens 7500 \
  --stride 3750 \
  --trust-remote-code \
  --output-suffix jina-v3 \
  --force-recompute
