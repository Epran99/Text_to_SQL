#!/bin/bash
#SBATCH --job-name=inst_phi15
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --exclude=ailab-l4-04
#SBATCH --output=instruct_phi15_%j.out
#SBATCH --error=instruct_phi15_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate

# Load HF_TOKEN from a non-committed file.
[ -f .env ] && source .env

# Stage 1: general instruction tuning before BIRD SFT.
# phi-1.5 ships base-only by design (Microsoft did not RLHF or instruction
# tune it). 2048 positional cap; max_length=1024 is comfortable.
# Pre-training already includes synthetic textbook + some code, so the Stage 1
# uplift may be smaller than for gpt-neo/pythia/opt -- still run it for
# consistency across the four base models.
python3 scripts/run_instruction_tuning.py \
    --single phi15 \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 2e-4 \
    --max_length 1024 \
    --lora_r 128 \
    --neftune_alpha 5.0 \
    --resume
