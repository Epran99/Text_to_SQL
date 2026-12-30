#!/bin/bash
#SBATCH --job-name=e2_bird_llm
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_bird_llm_%j.out
#SBATCH --error=e2_bird_llm_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# E2 prompting ablation for the 2 LLM baselines on BIRD dev (no adapter, just
# the base instruct models). Walltime 12h (max) -- 7-8B at 4-bit takes ~2-3h
# per (model, strategy), so both strategies x 2 models = ~8-12h.
#
# These LLMs have 4096+ context windows -- no Pythia-style truncation issues.
#
# Outputs:
#   results/tables/e2_few_shot_bird_llm.csv
#   results/tables/e2_chain_of_thought_bird_llm.csv

MODELS="llama-3.1-8b,qwen2.5-coder-7b"

echo "=== Few-shot BIRD (2 LLMs) ==="
python3 scripts/run_e2_baselines.py \
    --strategy few_shot \
    --benchmark bird \
    --model "$MODELS" \
    --suffix _llm

echo
echo "=== Chain-of-thought BIRD (2 LLMs) ==="
python3 scripts/run_e2_baselines.py \
    --strategy chain_of_thought \
    --benchmark bird \
    --model "$MODELS" \
    --suffix _llm

echo
echo "E2 BIRD-LLM eval complete."
