#!/bin/bash
#SBATCH --job-name=test_llama
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=test_llama_%j.out
#SBATCH --error=test_llama_%j.err

cd $SLURM_SUBMIT_DIR

# Using --limit 1 to test exactly 1 query as requested
python3 scripts/run_batch_bird_llama.py --limit 1
