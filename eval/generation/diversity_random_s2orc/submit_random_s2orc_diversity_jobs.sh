#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# Submit random-S2ORC diversity generation jobs for Q303-I-* models.

MODELS=(1 5 11 17)

for idx in "${MODELS[@]}"; do
  echo "Submitting random S2ORC diversity job for model_idx=$idx"
  sbatch generate_random_s2orc_diversity_outputs.sbatch --model_idx "$idx" --verify_expected_count
  sleep 2
done
