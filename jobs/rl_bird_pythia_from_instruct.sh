#!/bin/bash
#SBATCH --job-name=rl_pythia_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_bird_pythia_from_instruct_%j.out
#SBATCH --error=rl_bird_pythia_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 3 of the Group A pipeline: GRPO RL post-training on top of the
# Stage 2 from-instruct SFT adapter for pythia-2.8b.
#
# Input:  src/models/bird-lora-pythia-from-instruct/    (Stage 2 adapter)
# Output: src/models/bird-lora-pythia-from-instruct-rl/ (Stage 3 adapter)
#
# Pythia is the largest of the three Group A models (2.8B) and slower per step.
# If GPU memory is tight from the K=4 rollouts + LoRA r=128 inherited from the
# Stage 1->2 chain, try lowering --num_generations to 2 (loses reward variance
# information but cuts per-step memory ~2x).
#
# Walltime estimate: ~4-6h.
python3 scripts/run_grpo_sql.py \
    --model pythia \
    --sft_adapter src/models/bird-lora-pythia-from-instruct \
    --output_suffix=-from-instruct-rl \
    --max_examples 1500 \
    --num_generations 4 \
    --num_train_epochs 1 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --beta 0.04
