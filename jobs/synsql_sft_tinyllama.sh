#!/bin/bash
#SBATCH --job-name=synsql_tinyllama
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --exclude=ailab-l4-04
#SBATCH --output=synsql_sft_tinyllama_%j.out
#SBATCH --error=synsql_sft_tinyllama_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# ijson is required to stream the 6.5 GB SynSQL JSON file safely.
pip install -q ijson

# SLM-SQL Stage 1: SFT on a 200K subset of SynsQL-Think-916k.
# First job submission will download the ~6.5 GB dataset to the HF cache; reused
# from cache thereafter. --resume picks up from the latest checkpoint if any
# (each model needs roughly 1-2 SLURM jobs to finish 2 epochs on 200K).
python3 scripts/run_synsql_sft.py \
    --single tinyllama \
    --subset_size 200000 \
    --epochs 2 \
    --lr 1e-4 \
    --lora_r 32 \
    --grad_accum 8 \
    --save_steps 500 \
    --eval_steps 2500 \
    --resume
