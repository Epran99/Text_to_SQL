#!/bin/bash
# ============================================================
#  e3_e6_analysis.sh — SLURM job: Post-hoc analysis (E3–E6)
#  Runs on CPU after E1 and E2 inference are complete.
#
#  Usage:
#    sbatch jobs/e3_e6_analysis.sh
#    sbatch jobs/e3_e6_analysis.sh E3         # single experiment
# ============================================================

#SBATCH --job-name=analysis
#SBATCH --partition=cpu          # CPU partition (no GPU needed)
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/logs/analysis_%j.out
#SBATCH --error=experiments/logs/analysis_%j.err

set -e

EXPERIMENT="${1:-all}"           # default: run all analyses
PROJECT_DIR="$HOME/text_sql"
VENV_DIR="$PROJECT_DIR/.venv"

echo "============================================"
echo "  Post-hoc Analysis: $EXPERIMENT"
echo "  Node: $(hostname)"
echo "  Date: $(date)"
echo "============================================"

module purge
module load python/3.11

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

mkdir -p results/tables results/figures

python scripts/run_analysis.py --experiment "$EXPERIMENT"

echo ""
echo "============================================"
echo "  Analysis complete: $(date)"
echo "  Results in: results/tables/"
echo "============================================"
