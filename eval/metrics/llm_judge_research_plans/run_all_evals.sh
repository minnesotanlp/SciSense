#!/bin/bash
set -euo pipefail

MODEL_NAME="${1:-sft_15k_both_Qwen_Qwen3-32B}"

SBATCH_SCRIPT="/home/jmooney/sciphi-prod/eval/benchmark_evals/SuperGPQA/run_one_model.sbatch"

sbatch "$SBATCH_SCRIPT" "$MODEL_NAME"