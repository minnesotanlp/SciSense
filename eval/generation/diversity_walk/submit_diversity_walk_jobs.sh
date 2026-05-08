#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# Submit diversity generation jobs with citation-network walk perturbations.
# Temporary scope: run only Q303-I-* models.

# Only Q303-I-* models for now:
#   1  -> Q303-I-None
#   5  -> Q303-I-Both
#   11 -> Q303-I-Infer
#   17 -> Q303-I-Target
MODELS=(1 5 11 17)

for idx in "${MODELS[@]}"; do
  echo "Submitting job for model_idx=$idx with walk sweep 0..20"
  sbatch generate_diversity_walk_outputs.sbatch --model_idx "$idx" --walk_start 0 --walk_end 20 --verify_expected_count
  sleep 2
done
