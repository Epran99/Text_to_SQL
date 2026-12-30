#!/bin/bash
#SBATCH --job-name=spider_fs
#SBATCH --partition=l4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=spider_fs_%j.out
#SBATCH --error=spider_fs_%j.err

# Load modules or activate environment if needed
# module load python/3.10
# source ~/myenv/bin/activate

cd $SLURM_SUBMIT_DIR

python3 scripts/run_spider_fewshot.py
