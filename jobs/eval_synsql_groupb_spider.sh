#!/bin/bash
#SBATCH --job-name=ev_ss_b_spider
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=eval_synsql_groupb_spider_%j.out
#SBATCH --error=eval_synsql_groupb_spider_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Group B SynSQL adapters (synsql-lora-{id}) on Spider dev.
# Uses strategy=synsql_zero_shot (matches SynSQL training format) + <answer>
# extraction in slm_wrapper. Adapters missing on disk are logged and skipped,
# so this is safe to submit before all models finish training.
python3 scripts/run_synsql_eval.py \
    --benchmark spider \
    --model "tinyllama-1.1b,qwen2.5-1.5b,smollm2-1.7b,gemma-2b,qwen2.5-3b,phi-3-3.8b" \
    --suffix "" \
    --max_new_tokens 768
