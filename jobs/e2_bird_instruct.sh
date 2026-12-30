#!/bin/bash
#SBATCH --job-name=e2_bird_instruct
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=e2_bird_instruct_%j.out
#SBATCH --error=e2_bird_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# E2 prompting ablation for the 3 Group A Stage 1 instruct adapters on BIRD dev.
# Walltime 12h (max) so the combined few_shot + CoT pass fits.
#
# Pythia at 2.8B has a 2048-token positional cap that previously OOMed at the
# default INFERENCE_BATCH_SIZE=8 during BIRD few-shot/CoT prefills. We now use
# per-model overrides in experiments/experiment_plan.yaml (batch_size=1,
# max_new_tokens=256 for pythia-2.8b) so all 3 models can run both strategies.
#
# Outputs:
#   results/tables/e2_few_shot_bird_instruct.csv         (3 rows)
#   results/tables/e2_chain_of_thought_bird_instruct.csv (3 rows)

echo "=== Few-shot BIRD (all 3 instruct adapters) ==="
python3 scripts/run_e2_instruct_lora.py \
    --strategy few_shot --benchmark bird

echo
echo "=== Chain-of-thought BIRD (all 3 instruct adapters) ==="
python3 scripts/run_e2_instruct_lora.py \
    --strategy chain_of_thought --benchmark bird

echo
echo "E2 BIRD-instruct eval complete."
