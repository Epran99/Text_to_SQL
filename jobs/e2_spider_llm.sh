#!/bin/bash
#SBATCH --job-name=e2_spider_llm
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_spider_llm_%j.out
#SBATCH --error=e2_spider_llm_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# E2 prompting ablation for the 2 LLM baselines on Spider dev. Walltime 12h
# (max) for safety -- Spider is shorter than BIRD (~1034 examples, smaller
# schemas) so this should finish in ~5-7h, but the max walltime keeps margin.
#
# Outputs:
#   results/tables/e2_few_shot_spider_llm.csv
#   results/tables/e2_chain_of_thought_spider_llm.csv

MODELS="llama-3.1-8b,qwen2.5-coder-7b"

echo "=== Few-shot Spider (2 LLMs) ==="
python3 scripts/run_e2_baselines.py \
    --strategy few_shot \
    --benchmark spider \
    --model "$MODELS" \
    --suffix _llm

echo
echo "=== Chain-of-thought Spider (2 LLMs) ==="
python3 scripts/run_e2_baselines.py \
    --strategy chain_of_thought \
    --benchmark spider \
    --model "$MODELS" \
    --suffix _llm

echo
echo "E2 Spider-LLM eval complete."
