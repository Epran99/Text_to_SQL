#!/bin/bash
#SBATCH --job-name=bird_llama_batch
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=bird_llama_batch_%j.out
#SBATCH --error=bird_llama_batch_%j.err

# Load modules or activate environment if needed
# module load python/3.10
# source ~/myenv/bin/activate

cd $SLURM_SUBMIT_DIR


python3 scripts/run_batch_bird_llama.py
