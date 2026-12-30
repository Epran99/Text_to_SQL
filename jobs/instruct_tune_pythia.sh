#!/bin/bash
#SBATCH --job-name=inst_pythia
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --exclude=ailab-l4-04
#SBATCH --output=instruct_pythia_%j.out
#SBATCH --error=instruct_pythia_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate

# Load HF_TOKEN from a non-committed file (rotate the one currently leaked in
# jobs/ft_bird_*.sh -- it is visible in git history!).
[ -f .env ] && source .env

# Stage 1: general instruction tuning before BIRD SFT.
# pythia-2.8B has a 2048 positional cap; batch_size auto-set to 2 in the script
# (it's the largest of the three base models so per-step memory is tighter).
python3 scripts/run_instruction_tuning.py \
    --single pythia \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 2e-4 \
    --max_length 1024 \
    --lora_r 128 \
    --neftune_alpha 5.0 \
    --resume
