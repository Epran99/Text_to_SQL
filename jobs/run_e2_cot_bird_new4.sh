#!/bin/bash
#SBATCH --job-name=e2_cot_bird
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=e2_cot_bird_%j.out
#SBATCH --error=e2_cot_bird_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Chain-of-thought on BIRD dev for the 4 newly added models.
python3 scripts/run_e2_baselines.py --strategy chain_of_thought --benchmark bird
