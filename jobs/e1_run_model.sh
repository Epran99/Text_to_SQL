#!/bin/bash
# ============================================================
#  e1_run_model.sh — SLURM job: E1 benchmark comparison
#  Runs ONE model across all 3 benchmarks (zero-shot).
#
#  Usage:
#    sbatch jobs/e1_run_model.sh <model_id>
#
#  Example:
#    sbatch jobs/e1_run_model.sh tinyllama-1.1b
#    sbatch jobs/e1_run_model.sh llama-3.1-8b
# ============================================================

#SBATCH --job-name=e1_%1         # %1 = first positional arg (model_id)
#SBATCH --partition=gpu          # adjust to your cluster's GPU partition
#SBATCH --gres=gpu:1             # 1 × A6000 (48GB)
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00          # 12 hours max per model
#SBATCH --output=experiments/logs/e1_%x_%j.out
#SBATCH --error=experiments/logs/e1_%x_%j.err
#SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=your.email@university.edu   # uncomment & set

set -e

# ---- Configuration ----
MODEL_ID="${1:?ERROR: Pass model_id as first argument (e.g., tinyllama-1.1b)}"
PROJECT_DIR="$HOME/text_sql"
VENV_DIR="$PROJECT_DIR/.venv"

echo "============================================"
echo "  E1: Benchmark Comparison"
echo "  Model:  $MODEL_ID"
echo "  Node:   $(hostname)"
echo "  GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  Date:   $(date)"
echo "============================================"

# ---- Environment ----
module purge
module load python/3.11
module load cuda/12.1

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

# Create log directory
mkdir -p experiments/logs
mkdir -p results/predictions
mkdir -p results/tables

# ---- Run E1 for this model on all benchmarks ----
echo ""
echo "[$(date +%H:%M:%S)] Starting E1 inference for $MODEL_ID ..."
echo ""

python scripts/run_experiment.py \
    --experiment E1 \
    --model "$MODEL_ID" \
    --plan experiments/experiment_plan.yaml

echo ""
echo "[$(date +%H:%M:%S)] E1 complete for $MODEL_ID"
echo ""

# ---- GPU utilization summary ----
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
    --format=csv 2>/dev/null || true

echo "============================================"
echo "  Job finished: $(date)"
echo "============================================"
