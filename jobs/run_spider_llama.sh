#!/bin/bash
#SBATCH --job-name=sp_llama
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=sp_llama_%j.out
#SBATCH --error=sp_llama_%j.err

# Load modules or activate environment if needed
# module load python/3.10
# source ~/myenv/bin/activate

cd $SLURM_SUBMIT_DIR


python3 scripts/run_experiment_spider_llama.py

