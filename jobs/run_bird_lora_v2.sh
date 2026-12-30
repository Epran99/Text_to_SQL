#!/bin/bash
#SBATCH --job-name=eval_lora_bird_v2
#SBATCH --output=eval_lora_bird_v2_%j.out
#SBATCH --error=eval_lora_bird_v2_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=15

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
[ -f .env ] && source .env
# v2 adapters use lora_r=64 -> bigger memory footprint than v1.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export INFERENCE_BATCH_SIZE=4

# Evaluate v2 adapters on BIRD dev (only phi-3 and qwen2.5-3b have v2).
python3 scripts/run_bird_lora.py \
    --model "phi-3-3.8b,qwen2.5-3b" \
    --suffix=-v2
