#Hardcode for starting models to create
# Small models have an implicit of dp=2 for our below script, so we have their steps for the same number of instances
train_steps_small=24
train_steps_large=24
val_steps=1000

# Iterate over dataset.scan_inferred and dataset.scan_target combinations
# Ignore when both are false
for scan_inferred in true false; do
  for scan_target in true false; do
    if [ "$scan_inferred" = false ] && [ "$scan_target" = false ]; then
      continue
    fi

    # If either is false, halve both train_steps and val_steps to accomodate smaller datasets
    if [ "$scan_inferred" = false ] || [ "$scan_target" = false ]; then
      cur_train_steps_small=$((train_steps_small / 2))
      cur_train_steps_large=$((train_steps_large / 2))
      cur_val_steps_large=$((val_steps / 2))
      cur_val_steps_small=$((val_steps / 4))
    else
      cur_train_steps_small=$train_steps_small
      cur_train_steps_large=$train_steps_large
      cur_val_steps_large=$val_steps
      cur_val_steps_small=$((val_steps / 2))
    fi

    sbatch ../train_model_srun.sbatch --config /home/jmooney/sciphi-prod/sft/configs/instruct_variation.yaml \
        --override model.model_name=Qwen/Qwen3-4B-Instruct-2507 --override train.tp=4 --override train.sharding_level=0 \
        --override dataset.scan_inferred=$scan_inferred --override dataset.scan_target=$scan_target \
        --override train.steps=$cur_train_steps_small --override train.validation_steps=$cur_val_steps_small

    sleep 2

    sbatch --nodes=4 ../train_model_srun.sbatch --config /home/jmooney/sciphi-prod/sft/configs/instruct_variation.yaml \
        --override model.model_name=Qwen/Qwen3-30B-A3B-Instruct-2507 --override train.tp=4 --override train.pp=8 \
        --override train.nodes=4 --override train.sharding_level=3 \
        --override dataset.scan_inferred=$scan_inferred --override dataset.scan_target=$scan_target \
        --override train.steps=$cur_train_steps_large --override train.validation_steps=$cur_val_steps_large
    
    sleep 2

    sbatch ../train_model_srun.sbatch --config /home/jmooney/sciphi-prod/sft/configs/instruct_variation.yaml \
        --override model.model_name=google/gemma-3-4b-it --override train.tp=4 --override train.pp=2 --override train.sharding_level=0 \
        --override dataset.scan_inferred=$scan_inferred --override dataset.scan_target=$scan_target \
        --override train.steps=$cur_train_steps_large --override train.validation_steps=$cur_val_steps_large
    
    sleep 2

    sbatch --nodes=4 ../train_model_srun.sbatch --config /home/jmooney/sciphi-prod/sft/configs/instruct_variation.yaml \
        --override model.model_name=google/gemma-3-27b-it --override train.tp=16 --override train.pp=2 \
        --override train.nodes=4 --override train.sharding_level=3 \
        --override dataset.scan_inferred=$scan_inferred --override dataset.scan_target=$scan_target \
        --override train.steps=$cur_train_steps_large --override train.validation_steps=$cur_val_steps_large
    
    sleep 2
  done
done
