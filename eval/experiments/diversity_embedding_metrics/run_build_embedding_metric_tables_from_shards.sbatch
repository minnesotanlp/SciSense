#!/bin/bash
#SBATCH --job-name=embedding-metric-table
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HOME=/lustre/fs0/scratch/jmooney
export XDG_CACHE_HOME=$HOME/.cache
export PIP_CACHE_DIR=$HOME/.cache/pip
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=disabled
export TMPDIR=$HOME/tmp

mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR"

cd /home/jmooney/sciphi-prod

python -m eval.experiments.diversity_embedding_metrics.build_embedding_metric_tables \
  --bertscore-input-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/embedding_metric_results/bertscore_shards \
  --sms-input-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/embedding_metric_results/sms_shards \
  --output-csv /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/embedding_metric_results/embedding_metric_directory_table.csv \
  --output-md /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/embedding_metric_results/embedding_metric_directory_table.md
