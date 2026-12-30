#!/bin/bash
#SBATCH --job-name=ft_bird_llama
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/ft_bird_llama_%j.out
#SBATCH --error=logs/ft_bird_llama_%j.err

cd $SLURM_SUBMIT_DIR

# Ensure required libraries are installed
# pip install peft trl bitsandbytes accelerate datasets

# Activate virtual environment
source venv/bin/activate

# Ensure required packages for fine-tuning are installed
pip install -q peft trl bitsandbytes accelerate datasets

python3 scripts/run_finetuning_lora.py \
    --model_id "meta-llama/Meta-Llama-3.1-8B-Instruct" \
    --dataset_path "data/raw/bird/train.json" \
    --output_dir "models/adapters/llama-3-bird-lora" \
    --batch_size 2 \
    --grad_accum 4 \
    --epochs 1
