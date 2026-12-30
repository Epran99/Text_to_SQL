#!/bin/bash
#SBATCH --job-name=e_bird_cot_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=eval_bird_cot_from_instruct_%j.out
#SBATCH --error=eval_bird_cot_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Chain-of-thought BIRD eval for 3 Group A from-instruct adapters.
# Walltime ~5-7h (CoT prefix is short; Pythia still slowest).
# Output: results/tables/e2_chain_of_thought_bird_from_instruct.csv  (3 rows)

python3 scripts/run_e2_lora_from_instruct.py \
    --strategy chain_of_thought --benchmark bird

echo "Chain-of-thought BIRD from-instruct complete."
