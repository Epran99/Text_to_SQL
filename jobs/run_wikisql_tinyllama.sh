#!/bin/bash
#SBATCH --job-name=ws_tinyllama
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ws_tinyllama_%j.out
#SBATCH --error=ws_tinyllama_%j.err

set -euo pipefail

PROJECT_DIR="$HOME/Text_to_SQL"
cd "$PROJECT_DIR"

PYTHON="$PROJECT_DIR/venv/bin/python3"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
echo "Using: $PYTHON"
"$PYTHON" -c "import sys, transformers; print(sys.executable); print(transformers.__version__)"
mkdir -p experiments/logs

"$PYTHON" -s scripts/run_experiment_wikisql_tinyllama.py
