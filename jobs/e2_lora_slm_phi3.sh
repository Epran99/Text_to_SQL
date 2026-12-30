#!/bin/bash
#SBATCH --job-name=e2lora_phi3
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_lora_slm_phi3_%j.out
#SBATCH --error=e2_lora_slm_phi3_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Gap-fill: fine-tuned (BIRD-LoRA) few-shot + CoT for instruct SLM phi-3-3.8b.
# Runs the full grid (few_shot/CoT x BIRD/Spider = 4 cells) for this one model and
# writes results/tables/e2_lora_slm_phi3.csv (saved incrementally per cell).
# One of six per-model jobs run in parallel; merged into e2_*_lora_slm tables after.
#
# phi-3 (3.8B) is the largest SLM: few-shot/CoT prompts at the default batch 8
# OOM a 24G L4 during prefill (1.75 GiB short, ~2.3 GiB lost to fragmentation).
# Drop the inference batch to 4 (run_single reads INFERENCE_BATCH_SIZE when the
# model has no per-model override) and enable expandable segments to reclaim the
# fragmented reserve. Scoped to this job only -- the other five SLMs are fine at 8.
export INFERENCE_BATCH_SIZE=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 scripts/run_e2_lora_slm.py --model phi-3-3.8b
