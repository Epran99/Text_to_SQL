#!/bin/bash
#SBATCH --job-name=ft_phi3_v2_resume
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ft_phi3_v2_resume_%j.out
#SBATCH --error=ft_phi3_v2_resume_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Resume phi-3 v2 SFT from latest checkpoint under src/models/bird-lora-phi3-v2/.
# Recipe MUST match the original v2 launch (epochs=5, lr=5e-5, lora_r=64, max_length=4096).
python3 scripts/run_finetuning_all.py \
    --single phi3 \
    --epochs 5 \
    --lr 5e-5 \
    --lora_r 64 \
    --max_length 4096 \
    --output_suffix=-v2 \
    --resume
