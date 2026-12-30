#!/bin/bash
#SBATCH --job-name=eval_lora_bird_llama
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=15
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=eval_lora_bird_llama_%j.out
#SBATCH --error=eval_lora_bird_llama_%j.err

cd $SLURM_SUBMIT_DIR

source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
[ -f .env ] && source .env

python3 scripts/run_bird_lora_llama.py
