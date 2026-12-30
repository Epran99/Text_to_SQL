#!/bin/bash
#SBATCH --job-name=e1_opt
#SBATCH --output=e1_opt_%j.out
#SBATCH --error=e1_opt_%j.err
#SBATCH --time=08:00:00
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=15

# E1 zero-shot baseline for the newly added base model opt-1.3b
# Runs across all three benchmarks (Spider dev, BIRD dev, WikiSQL test).

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"
[ -f .env ] && source .env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p experiments/logs results/predictions results/tables

for BENCH in spider bird wikisql; do
    echo "=== E1 opt-1.3b on ${BENCH} ==="
    python3 scripts/run_experiment.py \
        --experiment E1 \
        --model opt-1.3b \
        --benchmark "${BENCH}"
done
