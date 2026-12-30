#!/bin/bash
#SBATCH --job-name=e2_spider_instruct
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_spider_instruct_%j.out
#SBATCH --error=e2_spider_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# E2 prompting ablation for the 3 Group A Stage 1 instruct adapters on Spider dev.
# Walltime 12h (max) so combined few_shot + CoT fits with buffer (Spider has
# ~1034 examples and shorter schemas than BIRD, so should be substantially
# faster than the BIRD job).
#
# Pythia uses per-model overrides (batch_size=1, max_new_tokens=256) from
# experiments/experiment_plan.yaml so all 3 models can run both strategies.
#
# Outputs:
#   results/tables/e2_few_shot_spider_instruct.csv         (3 rows)
#   results/tables/e2_chain_of_thought_spider_instruct.csv (3 rows)

echo "=== Few-shot Spider (all 3 instruct adapters) ==="
python3 scripts/run_e2_instruct_lora.py \
    --strategy few_shot --benchmark spider

echo
echo "=== Chain-of-thought Spider (all 3 instruct adapters) ==="
python3 scripts/run_e2_instruct_lora.py \
    --strategy chain_of_thought --benchmark spider

echo
echo "E2 Spider-instruct eval complete."
