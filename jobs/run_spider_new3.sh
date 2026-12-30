#!/bin/bash
#SBATCH --job-name=bl_spider_new3
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=bl_spider_new3_%j.out
#SBATCH --error=bl_spider_new3_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Zero-shot baseline (no LoRA) for the 3 newly added SLMs on Spider dev.
python3 scripts/run_spider.py --model "qwen2.5-1.5b,qwen2.5-3b,smollm2-1.7b"
