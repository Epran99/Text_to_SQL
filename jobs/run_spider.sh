#!/bin/bash
# ============================================================
#  run_spider.sh — Run E1 on Spider for all 6 SLMs
#
#  Usage:  sbatch jobs/run_spider.sh
# ============================================================

#SBATCH --job-name=e1_spider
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
  echo "Running: $model on spider"
  echo "Started: $(date)"
  echo "========================================"
  python3 scripts/run_experiment.py \
    --experiment E1 \
    --model "$model" \
    --benchmark spider
  echo "Finished $model on spider at $(date)"
  echo ""
done

echo "All SLMs completed on Spider at $(date)"
