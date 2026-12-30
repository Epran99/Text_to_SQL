#!/bin/bash
#SBATCH --job-name=bl_bird_qwencoder7
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=bl_bird_qwencoder7_%j.out
#SBATCH --error=bl_bird_qwencoder7_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Zero-shot baseline (no LoRA) for Qwen2.5-Coder-7B on BIRD dev.
python3 scripts/run_bird.py --model qwen2.5-coder-7b
