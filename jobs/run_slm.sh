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
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/logs/e1_%x_%j.out
#SBATCH --error=experiments/logs/e1_%x_%j.err

set -e

MODEL_ID="${1:?ERROR: Pass model_id as arg 1 (e.g. tinyllama-1.1b)}"
BENCHMARK="${2:?ERROR: Pass benchmark as arg 2 (spider/bird/wikisql)}"

PROJECT_DIR="$HOME/Text_to_SQL"
cd "$PROJECT_DIR"

# ---- Environment ----
source venv/bin/activate

# ---- Info ----
echo "============================================"
echo "  E1: $MODEL_ID × $BENCHMARK"
echo "  Node: $(hostname)"
echo "  GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo N/A)"
echo "  Date: $(date)"
echo "============================================"
echo ""

# ---- Ensure directories ----
mkdir -p experiments/logs results/predictions results/tables

# ---- Run ----
python scripts/run_experiment.py \
    --experiment E1 \
    --model "$MODEL_ID" \
    --benchmark "$BENCHMARK"

echo ""
echo "Done: $(date)"
nvidia-smi 2>/dev/null || true
