#!/bin/bash
#SBATCH --job-name=ss_gptneo_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=synsql_sft_gptneo_from_instruct_%j.out
#SBATCH --error=synsql_sft_gptneo_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# ijson required for streaming the 6.5 GB SynSQL JSON file.
pip install -q ijson

# Group A Stage 2 (SynSQL track): SynSQL SFT continuing from Stage 1 instruct
# adapter (src/models/instruct-lora-gptneo/). Parallel to the existing BIRD
# track (src/models/bird-lora-gptneo-from-instruct/) -- both start from the
# same Stage 1 adapter, differ only in Stage 2 dataset.
#
# Output: src/models/synsql-lora-gptneo-from-instruct/
#
# Expected: ~50K steps at ~3-4 sec/step = ~42-56 hours total. Needs ~4-5
# SLURM resubmits (with --resume). Walltime cap is 12h per submission.
# 10-15% of SynSQL examples will be right-truncated by the 2048 ctx cap.

python3 scripts/run_synsql_sft.py \
    --single gptneo \
    --start_from_adapter src/models/instruct-lora-gptneo \
    --output_suffix=-from-instruct \
    --subset_size 200000 \
    --epochs 2 \
    --lr 1e-4 \
    --grad_accum 8 \
    --save_steps 500 \
    --eval_steps 2500 \
    --resume
