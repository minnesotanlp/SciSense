
sbatch ../train_qwen3.sbatch --config /home/jmooney/sciphi-prod/sft/configs/checkpoint_testing.yaml \
--override train.checkpoint_model=false

sleep 5
 
sbatch ../train_qwen3.sbatch --config /home/jmooney/sciphi-prod/sft/configs/checkpoint_testing.yaml \
--override train.checkpoint_model=true