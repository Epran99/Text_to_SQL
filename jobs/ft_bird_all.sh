#!/bin/bash
#SBATCH --job-name=ft_bird_all
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=ft_bird_all_%j.out
#SBATCH --error=ft_bird_all_%j.err

cd $SLURM_SUBMIT_DIR

source venv/bin/activate

# Required for gated repos like google/gemma-2b-it
[ -f .env ] && source .env

# tinyllama already trained successfully in job 813036; skip it here.
python3 scripts/run_finetuning_all.py \
    --dataset_path "data/raw/bird/train/train.json" \
    --db_root "data/raw/bird/train/train_databases" \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 1e-4 \
    --max_length 4096 \
    --lora_r 32 \
    --only "gptneo,phi15,gemma,pythia,phi3"
