#!/bin/bash
#SBATCH --job-name=rl_phi3
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_phi3_%j.out
#SBATCH --error=rl_phi3_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Memory tuning: phi-3 v2 (lora_r=64) + 4 GRPO rollouts OOMs on 22GB L4.
# Mitigate fragmentation and shrink rollout group.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# GRPO from phi-3 v2 SFT adapter. Output -> src/models/bird-lora-phi3-rl
python3 scripts/run_grpo_sql.py \
    --model phi3 \
    --sft_adapter src/models/bird-lora-phi3-v2 \
    --output_suffix=-rl \
    --max_examples 1500 \
    --num_generations 2 \
    --num_train_epochs 1 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --beta 0.04
