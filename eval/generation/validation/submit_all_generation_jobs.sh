#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

for idx in 2 3 6 7 12 13 18 19; do
  echo "Submitting job for model_idx=$idx"
  sbatch generate_validation_outputs.sbatch --model_idx "$idx"

  sleep 2
done
