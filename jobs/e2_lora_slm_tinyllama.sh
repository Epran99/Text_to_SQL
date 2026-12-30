#!/bin/bash
#SBATCH --job-name=e2lora_tinyllama
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_lora_slm_tinyllama_%j.out
#SBATCH --error=e2_lora_slm_tinyllama_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Gap-fill: fine-tuned (BIRD-LoRA) few-shot + CoT for instruct SLM tinyllama-1.1b.
# Runs the full grid (few_shot/CoT x BIRD/Spider = 4 cells) for this one model and
# writes results/tables/e2_lora_slm_tinyllama.csv (saved incrementally per cell).
# One of six per-model jobs run in parallel; merged into e2_*_lora_slm tables after.
python3 scripts/run_e2_lora_slm.py --model tinyllama-1.1b
