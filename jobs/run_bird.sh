#!/bin/bash
# ============================================================
#  run_bird.sh — Run E1 on BIRD for all 6 SLMs
#
#  Usage:  sbatch jobs/run_bird.sh
# ============================================================

#SBATCH --job-name=e1_bird
#SBATCH --partition=batch
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/logs/e1_bird_%j.out
#SBATCH --error=experiments/logs/e1_bird_%j.err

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
  echo "Running: $model on bird"
  echo "Started: $(date)"
  echo "========================================"
  python scripts/run_experiment.py \
    --experiment E1 \
    --model "$model" \
    --benchmark bird
  echo "Finished $model on bird at $(date)"
  echo ""
done

echo "All SLMs completed on BIRD at $(date)"
