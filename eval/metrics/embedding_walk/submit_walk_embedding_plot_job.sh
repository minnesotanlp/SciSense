#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# Sequential visualization stage.

echo "Submitting walk embedding plotting job"
sbatch run_walk_embedding_plots.sbatch "$@"
