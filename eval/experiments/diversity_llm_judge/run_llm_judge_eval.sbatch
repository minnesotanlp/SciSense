#!/bin/bash
#SBATCH --job-name=llm-judge-qall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --output=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/logs/%x-%j.out

#SBATCH --container-image=/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+vllm+25.09-py3.sqsh
#SBATCH --container-mounts=/home/jmooney:/home/jmooney,/lustre/fs0/scratch/jmooney:/lustre/fs0/scratch/jmooney,/lustre/fs0/scratch/shared:/lustre/fs0/scratch/shared

export HOME=/lustre/fs0/scratch/jmooney
export XDG_CACHE_HOME=$HOME/.cache
export PIP_CACHE_DIR=$HOME/.cache/pip

export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=disabled

export VLLM_CACHE_ROOT=$HOME/.cache/vllm
export TMPDIR=$HOME/tmp
export PYTHONNOUSERSITE=1

unset PYTHONPATH

mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TMPDIR"

cd /home/jmooney/sciphi-prod

JUDGE_MODEL_PATH=${SCISENSE_JUDGE_MODEL_PATH:-/lustre/fs0/scratch/jmooney/hf_cache/hub/models--Qwen--Qwen3.5-35B-A3B-FP8/snapshots/latest}

python -m eval.experiments.diversity_llm_judge.evaluate_llm_judge_instances \
  --base-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs \
  --model-path "$JUDGE_MODEL_PATH" \
  --prompt-template /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/new_judge_prompt.jinja \
  --tensor-parallel-size 8 \
  --max-model-len 245760 \
  --gpu-memory-utilization 0.92 \
  --batch-size 12 \
  --max-num-batched-tokens 98304 \
  --output-max-tokens 32 \
  --repair-max-tokens 32

python -m eval.experiments.diversity_llm_judge.build_llm_judge_tables \
  --scores-jsonl /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_instance_scores.jsonl \
  --output-dir /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs

python -m eval.experiments.diversity_llm_judge.build_rubric_summary_tables \
  --scores-jsonl /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_instance_scores.jsonl \
  --output-csv /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_paper_summary.csv \
  --output-md /lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs/llm_judge_paper_summary.md
