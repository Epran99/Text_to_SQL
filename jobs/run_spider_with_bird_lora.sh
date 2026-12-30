#!/bin/bash
#SBATCH --job-name=eval_bird_lora_spider
#SBATCH --output=eval_bird_lora_spider_%j.out
#SBATCH --error=eval_bird_lora_spider_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --mem=24G
#SBATCH --cpus-per-task=15

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
[ -f .env ] && source .env

# Cross-benchmark: BIRD-trained LoRA adapters evaluated on Spider dev.
# Adapters with missing dirs are auto-skipped.
python3 scripts/run_spider_with_bird_lora.py
