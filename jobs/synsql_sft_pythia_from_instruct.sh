#!/bin/bash
#SBATCH --job-name=ss_pythia_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=synsql_sft_pythia_from_instruct_%j.out
#SBATCH --error=synsql_sft_pythia_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

pip install -q ijson

# Group A Stage 2 (SynSQL track) for pythia-2.8b: SynSQL SFT continuing from
# src/models/instruct-lora-pythia/.
# Output: src/models/synsql-lora-pythia-from-instruct/
# Expected: ~50K steps × ~5-7 sec/step = ~70-100 h. Needs ~6-9 resubmits.
# Pythia is the largest of the 3 Group A models -- the slowest SynSQL chain run.

python3 scripts/run_synsql_sft.py \
    --single pythia \
    --start_from_adapter src/models/instruct-lora-pythia \
    --output_suffix=-from-instruct \
    --subset_size 200000 \
    --epochs 2 \
    --lr 1e-4 \
    --grad_accum 8 \
    --save_steps 500 \
    --eval_steps 2500 \
    --resume
