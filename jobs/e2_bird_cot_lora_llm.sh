#!/bin/bash
#SBATCH --job-name=e2_bird_cot_lora_llm
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_bird_cot_lora_llm_%j.out
#SBATCH --error=e2_bird_cot_lora_llm_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Gap-fill: BIRD chain-of-thought for the 2 LLMs (llama-3.1-8b, qwen2.5-coder-7b)
# WITH their BIRD-SFT LoRA adapters -- the one missing CoT cell per model. (Base
# CoT on both benchmarks and Spider CoT-LoRA already exist.)
#
# This is the CoT-only half of e2_bird_lora_llm.sh, run standalone: in the
# original job few-shot ran first and consumed the 10 h walltime, so the CoT step
# never finished (e2_few_shot_bird_lora_llm.csv landed; the CoT CSV did not).
# Giving CoT the full 12 h slot avoids repeating that. run_e2_lora_llm.py runs
# both LLMs in one process and writes both rows together (no clobber).
#
# Output: results/tables/e2_chain_of_thought_bird_lora_llm.csv (2 rows)
echo "=== Chain-of-thought BIRD (2 LLMs + BIRD-SFT LoRA) ==="
python3 scripts/run_e2_lora_llm.py --strategy chain_of_thought --benchmark bird

echo
echo "BIRD CoT LoRA-LLM eval complete. Output: results/tables/e2_chain_of_thought_bird_lora_llm.csv"
