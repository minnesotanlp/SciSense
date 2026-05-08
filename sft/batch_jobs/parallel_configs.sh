for tp in 1 2 4 8; do
  for cp in 1 2 4 8; do
    for budget in 20000 40000 80000 160000 320000 640000; do
      for sharding_level in 0 1 2 3; do
        # Ensure that tp * cp <= 8
        if [ $((tp * cp)) -gt 8 ]; then
          continue
        fi
        sbatch ../train_qwen3.sbatch --config /home/jmooney/sciphi-prod/sft/configs/parallel_strats.yaml \
          --override train.tp=$tp \
          --override train.cp=$cp \
          --override dataset.character_budget=$budget \
          --override train.sharding_level=$sharding_level

        sleep 5
      done
    done
  done
done
