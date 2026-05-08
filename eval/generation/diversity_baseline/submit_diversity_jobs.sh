#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# Submit paper diversity evaluation jobs.

for idx in 0 1 2 3 4 5 6 7 10 11 12 13 16 17 18 19 22 23 24 25 26 27 28 29; do
  echo "Submitting job for model_idx=$idx"
  sbatch generate_diversity_outputs.sbatch --model_idx "$idx"
  sleep 2
done
