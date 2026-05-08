#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# Parallel compute stage: one job per model.

MODELS=(Q303-I-None Q303-I-Both Q303-I-Infer Q303-I-Target)

for model_name in "${MODELS[@]}"; do
  echo "Submitting random S2ORC embedding compute job for model=$model_name"
  sbatch run_random_s2orc_embedding_compute.sbatch --model_filter "$model_name"
  sleep 2
done
