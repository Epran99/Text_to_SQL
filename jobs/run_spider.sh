#!/bin/bash
#SBATCH --job-name=spider
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=spider_%j.out
#SBATCH --error=spider_%j.err

# Load modules or activate environment if needed
# module load python/3.10
# source ~/myenv/bin/activate

cd $SLURM_SUBMIT_DIR


python3 scripts/run_spider.py
