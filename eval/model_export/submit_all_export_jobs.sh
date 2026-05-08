#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Submit export jobs for models 6-21
# (models 0-5 are already exported or commented out)

for idx in 12; do
  echo "Submitting export job for model_idx=$idx"
  sbatch export_hf_model.sbatch --model_idx "$idx"
done
