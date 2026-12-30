#!/bin/bash
#SBATCH --job-name=e_bird_zs_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=eval_bird_zero_from_instruct_%j.out
#SBATCH --error=eval_bird_zero_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Zero-shot BIRD eval for 3 Group A from-instruct adapters.
# Walltime ~5-7h (3 models, Pythia ~5-8x slower due to batch_size=1 override).
# Output: results/tables/e1_bird_lora_from_instruct.csv  (3 rows x metrics)

python3 scripts/run_bird_lora.py \
    --model gpt-neo-1.3b,phi-1.5,pythia-2.8b \
    --suffix=-from-instruct \
    --output results/tables/e1_bird_lora_from_instruct.csv

echo "Zero-shot BIRD from-instruct complete."
