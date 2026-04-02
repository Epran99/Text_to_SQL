#!/bin/bash
# ============================================================
#  run_slm.sh — Run E1 experiment for one SLM on one benchmark
#
#  Usage:
#    sbatch jobs/run_slm.sh <model_id> <benchmark>
#
#  Examples:
#    sbatch jobs/run_slm.sh tinyllama-1.1b spider
#    sbatch jobs/run_slm.sh phi-3-3.8b bird
#
#  To submit all 6 SLMs × 3 benchmarks:
#    for model in tinyllama-1.1b gpt-neo-1.3b phi-1.5 gemma-2b pythia-2.8b phi-3-3.8b; do
#      for bench in spider bird wikisql; do
#        sbatch jobs/run_slm.sh $model $bench
#      done
#    done
# ============================================================

#SBATCH --job-name=slm_e1
#SBATCH --partition=batch
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/logs/e1_%x_%j.out
#SBATCH --error=experiments/logs/e1_%x_%j.err

PROJECT_DIR="$HOME/Text_to_SQL"
cd "$PROJECT_DIR"

python scripts/run_experiment.py