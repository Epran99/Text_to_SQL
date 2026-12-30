#!/bin/bash
#SBATCH --job-name=eval_lora_spider_rl
#SBATCH --output=eval_lora_spider_rl_%j.out
#SBATCH --error=eval_lora_spider_rl_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=15

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
[ -f .env ] && source .env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export INFERENCE_BATCH_SIZE=4

# Cross-benchmark: BIRD-trained RL adapters evaluated on Spider dev.
python3 scripts/run_spider_with_bird_lora.py \
    --model "qwen2.5-3b" \
    --suffix=-rl
