#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUTPUT_ROOT=/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs
mkdir -p "$OUTPUT_ROOT/embedding_metric_results/bertscore_shards" "$OUTPUT_ROOT/embedding_metric_results/sms_shards" "$OUTPUT_ROOT/logs"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN must be set before submission" >&2
  exit 1
fi

MANIFEST="$OUTPUT_ROOT/embedding_metric_results/submission_manifest.tsv"
printf "order\tmetric\tdirectory\tshard\tjob_id\ttimestamp\n" > "$MANIFEST"

DIRECTORIES=(
  G4-I-Both
  G4-I-Infer
  G4-I-None
  G4-I-Target
  G27-I-Both
  G27-I-Infer
  G27-I-None
  G27-I-Target
  L3.1-70B-I-Both
  L3.1-70B-I-Infer
  L3.1-70B-I-None
  L3.1-70B-I-Target
  L3.2-3B-I-Both
  L3.2-3B-I-Infer
  L3.2-3B-I-None
  L3.2-3B-I-Target
  Q303-I-Both
  Q303-I-Infer
  Q303-I-None
  Q303-I-Target
  Q32-Both
  Q32-Infer
  Q32-Target
  Q4-Both
  Q4-I-Both
  Q4-I-Infer
  Q4-I-None
  Q4-I-Target
)

order=0
for dir in "${DIRECTORIES[@]}"; do
  for shard in 0 1; do
    for metric in bertscore sms; do
      if [[ "$metric" == "bertscore" ]]; then
        cmd=(sbatch --export=ALL,HF_TOKEN="$HF_TOKEN",DIRECTORY_NAME="$dir",SHARD_INDEX="$shard" /home/jmooney/sciphi-prod/eval/experiments/diversity_embedding_metrics/run_chunked_bertscore_shard.sbatch)
      else
        cmd=(sbatch --export=ALL,HF_TOKEN="$HF_TOKEN",DIRECTORY_NAME="$dir",SHARD_INDEX="$shard" /home/jmooney/sciphi-prod/eval/experiments/diversity_embedding_metrics/run_sentence_movers_shard.sbatch)
      fi

      output="$("${cmd[@]}")"
      job_id="$(awk '{print $4}' <<<"$output")"
      timestamp="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$order" "$metric" "$dir" "$shard" "$job_id" "$timestamp" >> "$MANIFEST"
      echo "$output"
      order=$((order + 1))
      sleep 5
    done
  done
done
