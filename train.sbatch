#!/bin/bash
#SBATCH --job-name=eshan
#SBATCH --partition=gpu-a100-q
#SBATCH --gres=gpu:a100:1           # 4 GPUs on a single node
#SBATCH --cpus-per-task=28
#SBATCH --mem=112G                 # 16GB per GPU process (4 * 16GB)
#SBATCH --time=99:00:00
#SBATCH --output=logs/ss_t%j.out
#SBATCH --error=logs/ss_t%j.err



python scripts/train.py pi06_test_eshan --exp_name pi06_v1 --fsdp_devices 1 --data.repo_id tinkerbuggy/serve-wine-v1 --resume


# accelerate launch --num_processes=6 build_NLL.py \
#   --dms_dir data_split/cv_folds_singles_substitutions \
#   --output_dir saved_output_NLL \
#   --num_train_epochs 20 \
#   --per_device_train_batch_size 2 \
#   --per_device_eval_batch_size 128 \
#   --learning_rate 1e-4 \
#   --wandb_project NLL_lora \
#   --task MLP \
#   --logging_steps 10 \
#   --checkpoint_path saved_output_NLL/checkpoint-60400 \
#   --wandb_run_id wzjgbhm3 \
#   --wandb_run_name saved_output_NLL



# # changes : 

# # if it hangs on eval, set ddp_find_unused_parameters=False, # Set to False to avoid parameter reuse detection