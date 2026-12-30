#!/bin/bash
#SBATCH --job-name=eval_llm_spider
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=eval_lora_llm_spider_%j.out
#SBATCH --error=eval_lora_llm_spider_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Spider dev eval for the 2 LLM baselines (Llama-3.1-8B, Qwen2.5-Coder-7B) with
# their BIRD-SFT LoRA adapters (cross-benchmark transfer).
# Adapters: src/models/bird-lora-{llama,qwencoder7}/
# Walltime estimate: ~2-3h (Spider ~1034 examples, shorter schemas than BIRD).
# Output: results/tables/e1_spider_lora_llm.csv (2 rows x metrics).

python3 scripts/run_spider_lora_llm.py

echo
echo "Spider LLM eval complete. Summary: results/tables/e1_spider_lora_llm.csv"
