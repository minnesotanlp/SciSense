for sharding_level in 0 1 2 3; do
    sbatch ../train_qwen3.sbatch --config /home/jmooney/sciphi-prod/sft/configs/checkpoint_testing.yaml \
    --override train.sharding_level=${sharding_level}

    sleep 5
done