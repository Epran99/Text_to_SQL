#!/bin/bash
#SBATCH --job-name=bd_fs_qwencoder7
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=bird_fs_qwencoder7_%j.out
#SBATCH --error=bird_fs_qwencoder7_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Gap-fill: BIRD dev few-shot (base model, no LoRA) for Qwen2.5-Coder-7B -- the
# only missing cell vs Llama-3.1-8B in the E2 strategy sweep. n=3 exemplars
# (matches run_bird_fewshot_llama.py for apples-to-apples).
# 4-bit 7B + few-shot prompts fits a single 24G L4 (qwen-coder zero-shot ran on
# gpu:1); if it OOMs on the longer prompts, bump to --gres=gpu:2.
# Output: results/tables/e2_few_shot_bird_qwencoder7.csv
python3 scripts/run_bird_fewshot_qwencoder7.py
