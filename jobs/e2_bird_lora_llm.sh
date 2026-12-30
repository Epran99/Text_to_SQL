#!/bin/bash
#SBATCH --job-name=e2_bird_lora_llm
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=e2_bird_lora_llm_%j.out
#SBATCH --error=e2_bird_lora_llm_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# E2 prompting ablation for the 2 LLMs WITH their BIRD-SFT LoRA adapters on
# BIRD dev. Fills the bottom row of the 2x3 prompting matrix per LLM:
#   - "+LoRA + zero_shot"        already covered by eval_lora_llm_bird.sh
#   - "+LoRA + few_shot"         <-- THIS JOB
#   - "+LoRA + chain_of_thought" <-- THIS JOB
#
# Walltime estimate: ~3-4h total (BIRD ~1500 examples x 2 strategies x 2 models
# at ~2 sec/example based on actual training speed). 10h walltime gives buffer.
#
# Outputs:
#   results/tables/e2_few_shot_bird_lora_llm.csv
#   results/tables/e2_chain_of_thought_bird_lora_llm.csv

echo "=== Few-shot BIRD (2 LLMs + BIRD-SFT LoRA) ==="
python3 scripts/run_e2_lora_llm.py --strategy few_shot --benchmark bird

echo
echo "=== Chain-of-thought BIRD (2 LLMs + BIRD-SFT LoRA) ==="
python3 scripts/run_e2_lora_llm.py --strategy chain_of_thought --benchmark bird

echo
echo "E2 BIRD LoRA-LLM eval complete."
