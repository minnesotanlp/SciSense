for model_size in 1b; do
    sbatch ../train_model.sbatch --config /home/jmooney/sciphi-prod/sft/configs/gemma3_test.yaml \
    --override model.model_name=google/gemma-3-${model_size}-pt

    sleep 5
done