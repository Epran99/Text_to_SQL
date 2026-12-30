#!/bin/bash
#SBATCH --job-name=ss_phi15_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=synsql_sft_phi15_from_instruct_%j.out
#SBATCH --error=synsql_sft_phi15_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

pip install -q ijson

# Group A Stage 2 (SynSQL track) for phi-1.5: SynSQL SFT continuing from
# src/models/instruct-lora-phi15/.
# Output: src/models/synsql-lora-phi15-from-instruct/
# Expected: ~50K steps × ~3-4 sec/step = ~42-56 h. Needs ~4-5 resubmits.

python3 scripts/run_synsql_sft.py \
    --single phi15 \
    --start_from_adapter src/models/instruct-lora-phi15 \
    --output_suffix=-from-instruct \
    --subset_size 200000 \
    --epochs 2 \
    --lr 1e-4 \
    --grad_accum 8 \
    --save_steps 500 \
    --eval_steps 2500 \
    --resume
