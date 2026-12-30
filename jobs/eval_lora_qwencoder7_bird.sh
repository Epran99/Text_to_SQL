#!/bin/bash
#SBATCH --job-name=eval_qc7_lora_bird
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=eval_lora_qwencoder7_bird_%j.out
#SBATCH --error=eval_lora_qwencoder7_bird_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Gap-fill: BIRD dev LoRA zero-shot for Qwen2.5-Coder-7B ONLY (Llama already has
# this cell in e1_bird_lora_llama.csv). Re-uses the existing dual-LLM runner with
# --model so llama isn't re-evaluated. Strategy: lora_zero_shot.
# Adapter: src/models/bird-lora-qwencoder7/   Output: results/tables/e1_bird_lora_llm.csv
python3 scripts/run_bird_lora_llm.py --model qwen2.5-coder-7b

echo
echo "Qwen-Coder BIRD LoRA eval complete. Summary: results/tables/e1_bird_lora_llm.csv"
