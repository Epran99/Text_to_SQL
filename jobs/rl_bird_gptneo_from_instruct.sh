#!/bin/bash
#SBATCH --job-name=rl_gptneo_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_bird_gptneo_from_instruct_%j.out
#SBATCH --error=rl_bird_gptneo_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 3 of the Group A pipeline: GRPO RL post-training on top of the
# Stage 2 from-instruct SFT adapter for gpt-neo-1.3B.
#
# Input:  src/models/bird-lora-gptneo-from-instruct/   (Stage 2 adapter)
# Output: src/models/bird-lora-gptneo-from-instruct-rl/ (Stage 3 adapter)
#
# Same GRPO config as the existing rl_bird_phi3.sh (K=4 rollouts, lr 5e-6,
# beta 0.04 KL penalty). Execution-accuracy reward from src/training/sql_reward.py
# (which now uses ?mode=ro&immutable=1 for safe concurrent Ceph reads).
#
# Walltime estimate: ~2-4h for gpt-neo at this scale (1.3B base, K=4 rollouts
# on ~1500 BIRD train examples). 12h walltime gives buffer.
python3 scripts/run_grpo_sql.py \
    --model gptneo \
    --sft_adapter src/models/bird-lora-gptneo-from-instruct \
    --output_suffix=-from-instruct-rl \
    --max_examples 1500 \
    --num_generations 4 \
    --num_train_epochs 1 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --beta 0.04
