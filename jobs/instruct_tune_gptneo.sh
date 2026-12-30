#!/bin/bash
#SBATCH --job-name=inst_gptneo
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --exclude=ailab-l4-04
#SBATCH --output=instruct_gptneo_%j.out
#SBATCH --error=instruct_gptneo_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate

# Load HF_TOKEN from a non-committed file (rotate the one currently leaked in
# jobs/ft_bird_*.sh -- it is visible in git history!).
[ -f .env ] && source .env

# Stage 1: general instruction tuning before BIRD SFT.
# gpt-neo-1.3B has a 2048 positional cap; max_length=1024 is comfortable.
python3 scripts/run_instruction_tuning.py \
    --single gptneo \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 2e-4 \
    --max_length 1024 \
    --lora_r 128 \
    --neftune_alpha 5.0 \
    --resume
