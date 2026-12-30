#!/bin/bash
#SBATCH --job-name=rl_qwen3
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_qwen3_%j.out
#SBATCH --error=rl_qwen3_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# GRPO from qwen2.5-3b v2 SFT adapter. Output -> src/models/bird-lora-qwen3-rl
python3 scripts/run_grpo_sql.py \
    --model qwen3 \
    --sft_adapter src/models/bird-lora-qwen3-v2 \
    --output_suffix=-rl \
    --max_examples 1500 \
    --num_generations 4 \
    --num_train_epochs 1 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --beta 0.04
