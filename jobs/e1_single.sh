#!/bin/bash
# ============================================================
#  e1_single.sh — SLURM job: E1 for ONE model × ONE benchmark
#  Use this for finer-grained job control.
#
#  Usage:
#    sbatch jobs/e1_single.sh <model_id> <benchmark>
#
#  Example:
#    sbatch jobs/e1_single.sh tinyllama-1.1b spider
#    sbatch jobs/e1_single.sh mistral-7b wikisql
# ============================================================

#SBATCH --job-name=e1_single
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/logs/e1_%x_%j.out
#SBATCH --error=experiments/logs/e1_%x_%j.err

set -e

MODEL_ID="${1:?ERROR: Pass model_id as argument 1}"
BENCHMARK="${2:?ERROR: Pass benchmark as argument 2 (spider/bird/wikisql)}"
PROJECT_DIR="$HOME/text_sql"
VENV_DIR="$PROJECT_DIR/.venv"

echo "E1 Single Run: $MODEL_ID × $BENCHMARK"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Start: $(date)"

module purge
module load python/3.11
module load cuda/12.1

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

mkdir -p experiments/logs results/predictions results/tables

python scripts/run_experiment.py \
    --experiment E1 \
    --model "$MODEL_ID" \
    --benchmark "$BENCHMARK"

echo "Done: $(date)"
