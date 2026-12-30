#!/bin/bash
#SBATCH --job-name=e2_spider_lora_llm
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=e2_spider_lora_llm_%j.out
#SBATCH --error=e2_spider_lora_llm_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# E2 prompting ablation for the 2 LLMs WITH their BIRD-SFT LoRA adapters on
# Spider dev. Tests whether prompting strategies still help after task-specific
# SFT, AND whether BIRD->Spider transfer interacts with prompting.
#
# Walltime estimate: ~2-3h total (Spider ~1034 examples, shorter schemas).
# 8h walltime gives plenty of buffer.
#
# Outputs:
#   results/tables/e2_few_shot_spider_lora_llm.csv
#   results/tables/e2_chain_of_thought_spider_lora_llm.csv

echo "=== Few-shot Spider (2 LLMs + BIRD-SFT LoRA) ==="
python3 scripts/run_e2_lora_llm.py --strategy few_shot --benchmark spider

echo
echo "=== Chain-of-thought Spider (2 LLMs + BIRD-SFT LoRA) ==="
python3 scripts/run_e2_lora_llm.py --strategy chain_of_thought --benchmark spider

echo
echo "E2 Spider LoRA-LLM eval complete."
