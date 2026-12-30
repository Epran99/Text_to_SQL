#!/bin/bash
#SBATCH --job-name=ft_phi15
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=ft_bird_phi15_%j.out
#SBATCH --error=ft_bird_phi15_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# phi-1_5 has a 2048 positional cap; max_length is auto-clamped per model.
python3 scripts/run_finetuning_all.py \
    --single phi15 \
    --dataset_path "data/raw/bird/train/train.json" \
    --db_root "data/raw/bird/train/train_databases" \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 1e-4 \
    --max_length 4096 \
    --lora_r 32
