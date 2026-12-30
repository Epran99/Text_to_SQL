#!/bin/bash
#SBATCH --job-name=sp_fs_llama
#SBATCH --partition=l4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=spider_fs_llama_%j.out
#SBATCH --error=spider_fs_llama_%j.err

cd $SLURM_SUBMIT_DIR
python3 scripts/run_spider_fewshot_llama.py
