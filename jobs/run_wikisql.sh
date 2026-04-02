#!/bin/bash
# ============================================================
#  run_wikisql.sh — Run E1 on WikiSQL for all 6 SLMs
#
#  Usage:  sbatch jobs/run_wikisql.sh
# ============================================================

#SBATCH --job-name=e1_wikisql
#SBATCH --partition=batch
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/logs/%x_%j.out
#SBATCH --error=experiments/logs/%x_%j.err

set -e

PROJECT_DIR="$HOME/Text_to_SQL"
cd "$PROJECT_DIR"

source venv/bin/activate

MODELS=(
  tinyllama-1.1b
  gpt-neo-1.3b
  phi-1.5
  gemma-2b
  pythia-2.8b
  phi-3-3.8b
)

mkdir -p experiments/logs

for model in "${MODELS[@]}"; do
  echo "========================================"
  echo "Running: $model on wikisql"
  echo "Started: $(date)"
  echo "========================================"
  python3 scripts/run_experiment.py \
    --experiment E1 \
    --model "$model" \
    --benchmark wikisql
  echo "Finished $model on wikisql at $(date)"
  echo ""
done

echo "All SLMs completed on WikiSQL at $(date)"
