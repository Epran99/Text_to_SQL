#!/bin/bash
#SBATCH --job-name=ft_qwencoder7
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ft_bird_qwencoder7_%j.out
#SBATCH --error=ft_bird_qwencoder7_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# BIRD SFT for Qwen2.5-Coder-7B-Instruct. Matched settings with ft_bird_llama.sh
# for direct LLM-vs-LLM comparability: 3 epochs, lr 1e-4, max_length 4096,
# LoRA r=32. --resume picks up from the latest checkpoint if any.
python3 scripts/run_finetuning_all.py \
    --single qwencoder7 \
    --dataset_path "data/raw/bird/train/train.json" \
    --db_root "data/raw/bird/train/train_databases" \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 1e-4 \
    --max_length 4096 \
    --lora_r 32 \
    --resume
