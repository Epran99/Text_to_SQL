#!/bin/bash
# ============================================================
#  submit_test.sh — Quick test: run ONE small model on a few
#  examples to verify everything works before full submission.
#
#  Usage:
#    bash jobs/submit_test.sh
# ============================================================

#SBATCH --job-name=test_run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00          # 30 minutes
#SBATCH --output=experiments/logs/test_%j.out
#SBATCH --error=experiments/logs/test_%j.err

set -e

PROJECT_DIR="$HOME/text_sql"
VENV_DIR="$PROJECT_DIR/.venv"

echo "============================================"
echo "  TEST RUN — Verifying pipeline"
echo "  Node: $(hostname)"
echo "  Date: $(date)"
echo "============================================"

module purge
module load python/3.11
module load cuda/12.1

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

mkdir -p experiments/logs results/predictions

# GPU check
python3 -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"

echo ""
echo "--- Test: TinyLlama on Spider (10 examples) ---"
python scripts/run_experiment.py \
    --experiment E1 \
    --model tinyllama-1.1b \
    --benchmark spider \
    --limit 10

echo ""
echo "--- Test: checking results ---"
ls -la results/predictions/

echo ""
echo "============================================"
echo "  TEST PASSED: $(date)"
echo "  Pipeline works. Submit full jobs with:"
echo "    bash jobs/submit_all.sh"
echo "============================================"
