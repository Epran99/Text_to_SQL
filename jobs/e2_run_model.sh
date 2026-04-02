#!/bin/bash
# ============================================================
#  e2_run_model.sh — SLURM job: E2 prompting ablation
#  Runs ONE model with all 3 prompting strategies on Spider.
#
#  Usage:
#    sbatch jobs/e2_run_model.sh <model_id>
#
#  Example:
#    sbatch jobs/e2_run_model.sh llama-3.1-8b
# ============================================================

#SBATCH --job-name=e2_%1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1             # 1 × A6000 (48GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00          # 8 hours (3 strategies × Spider dev)
#SBATCH --output=experiments/logs/e2_%x_%j.out
#SBATCH --error=experiments/logs/e2_%x_%j.err
#SBATCH --mail-type=END,FAIL

set -e

MODEL_ID="${1:?ERROR: Pass model_id as first argument}"
PROJECT_DIR="$HOME/text_sql"
VENV_DIR="$PROJECT_DIR/.venv"

echo "============================================"
echo "  E2: Prompting Strategy Ablation"
echo "  Model:  $MODEL_ID"
echo "  Node:   $(hostname)"
echo "  GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  Date:   $(date)"
echo "============================================"

module purge
module load python/3.11
module load cuda/12.1

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

mkdir -p experiments/logs results/predictions results/tables

echo ""
echo "[$(date +%H:%M:%S)] Starting E2 inference for $MODEL_ID ..."
echo ""

python scripts/run_experiment.py \
    --experiment E2 \
    --model "$MODEL_ID" \
    --plan experiments/experiment_plan.yaml

echo ""
echo "[$(date +%H:%M:%S)] E2 complete for $MODEL_ID"
echo ""

nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
    --format=csv 2>/dev/null || true

echo "Job finished: $(date)"
