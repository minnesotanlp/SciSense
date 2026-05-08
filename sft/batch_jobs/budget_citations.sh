for budget in $(seq 2000 2000 100000); do
  sbatch ../train_qwen3.sbatch \
    --config /home/jmooney/sciphi-prod/sft/configs/budget_citation_base.yaml \
    --override dataset.character_budget=$budget \
    --override dataset.max_citations=100
  sleep 5
done

for max_citations in $(seq 0 1 15); do
  for budget in 5000 20000 50000 100000; do
    sbatch ../train_qwen3.sbatch \
      --config /home/jmooney/sciphi-prod/sft/configs/budget_citation_base.yaml \
      --override dataset.character_budget=$budget \
      --override dataset.max_citations=$max_citations
    sleep 5
  done
done