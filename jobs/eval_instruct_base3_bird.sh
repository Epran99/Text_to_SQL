#!/bin/bash
#SBATCH --job-name=eval_inst3_bird
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=eval_instruct_base3_bird_%j.out
#SBATCH --error=eval_instruct_base3_bird_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Baseline eval: all 3 Group A base models (post-Stage-1) on BIRD dev, zero-shot.
# Models:   gpt-neo-1.3b, phi-1.5, pythia-2.8b
# Adapters: src/models/instruct-lora-{gptneo,phi15,pythia}/
# (OPT-1.3B was removed from the pipeline after its eval failed; its adapter
# remains on disk but is no longer wired in.)
#
# Walltime estimate: ~4h (BIRD ~1500 examples x 3 models, pythia ~2x the cost
# of the two 1.3B-class models). 8h walltime gives buffer.
#
# Output: results/tables/e1_bird_instruct_lora.csv  (3 rows x metrics).
# Any model whose adapter directory is missing is logged and skipped.

python3 scripts/run_bird_instruct_lora.py

echo
echo "BIRD eval complete. Summary: results/tables/e1_bird_instruct_lora.csv"
