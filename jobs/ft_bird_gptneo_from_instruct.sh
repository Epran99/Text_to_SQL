#!/bin/bash
#SBATCH --job-name=ft_gptneo_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ft_bird_gptneo_from_instruct_%j.out
#SBATCH --error=ft_bird_gptneo_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 2 of the Group A pipeline: BIRD SFT continuing from the Stage 1
# instruction-tuned adapter (src/models/instruct-lora-gptneo/).
#
# Output:    src/models/bird-lora-gptneo-from-instruct/
# Compare against existing: src/models/bird-lora-gptneo/  (BIRD SFT from raw base)
# The pair answers RQ: "does Stage 1 instruction tuning help base models do
# better SQL after Stage 2 BIRD SFT?"
#
# LoRA rank/alpha inherited from Stage 1 adapter (r=128 / alpha=256, all-linear).
# --lora_r is ignored but kept for CLI compatibility.
python3 scripts/run_finetuning_all.py \
    --single gptneo \
    --start_from_adapter src/models/instruct-lora-gptneo \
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
