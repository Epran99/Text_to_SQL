#!/bin/bash
#SBATCH --job-name=e_bird_fs_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=eval_bird_few_from_instruct_%j.out
#SBATCH --error=eval_bird_few_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Few-shot BIRD eval for 3 Group A from-instruct adapters.
# Walltime ~6-9h (longer prompts than zero-shot, Pythia still the bottleneck).
# Output: results/tables/e2_few_shot_bird_from_instruct.csv  (3 rows)

python3 scripts/run_e2_lora_from_instruct.py \
    --strategy few_shot --benchmark bird

echo "Few-shot BIRD from-instruct complete."
