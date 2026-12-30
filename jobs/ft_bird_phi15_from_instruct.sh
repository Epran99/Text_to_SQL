#!/bin/bash
#SBATCH --job-name=ft_phi15_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ft_bird_phi15_from_instruct_%j.out
#SBATCH --error=ft_bird_phi15_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 2 of the Group A pipeline: BIRD SFT continuing from the Stage 1
# instruction-tuned adapter (src/models/instruct-lora-phi15/).
#
# Output:    src/models/bird-lora-phi15-from-instruct/
# Compare against existing: src/models/bird-lora-phi15/  (BIRD SFT from raw base)
python3 scripts/run_finetuning_all.py \
    --single phi15 \
    --start_from_adapter src/models/instruct-lora-phi15 \
    --output_suffix=-from-instruct \
    --dataset_path "data/raw/bird/train/train.json" \
    --db_root "data/raw/bird/train/train_databases" \
    --output_root "src/models" \
    --grad_accum 8 \
    --epochs 3 \
    --lr 1e-4 \
    --max_length 4096 \
    --lora_r 32 \
    --resume
