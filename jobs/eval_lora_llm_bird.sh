#!/bin/bash
#SBATCH --job-name=eval_llm_bird
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=eval_lora_llm_bird_%j.out
#SBATCH --error=eval_lora_llm_bird_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# BIRD dev eval for the 2 LLM baselines (Llama-3.1-8B, Qwen2.5-Coder-7B) with
# their BIRD-SFT LoRA adapters.
# Adapters: src/models/bird-lora-{llama,qwencoder7}/
# Walltime estimate: ~3-5h (BIRD ~1500 examples x 2 models, 7-8B at 4-bit + LoRA
# is roughly 2x the time of the smaller models). 8h gives buffer.
# Output: results/tables/e1_bird_lora_llm.csv (2 rows x metrics).

python3 scripts/run_bird_lora_llm.py

echo
echo "BIRD LLM eval complete. Summary: results/tables/e1_bird_lora_llm.csv"
