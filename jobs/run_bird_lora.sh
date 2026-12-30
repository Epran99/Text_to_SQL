#!/bin/bash
#SBATCH --job-name=eval_lora_bird
#SBATCH --output=lora_bird_%j.out
#SBATCH --error=lora_bird_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --mem=24G
#SBATCH --cpus-per-task=15

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
[ -f .env ] && source .env

# Runs all SLMs in scripts/run_bird_lora.py ALL_MODELS that have a saved
# adapter under src/models/bird-lora-*. Models with missing adapters are
# auto-skipped (see LORA_MAP check in the runner).
python3 scripts/run_bird_lora.py
