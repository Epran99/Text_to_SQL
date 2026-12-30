#!/bin/bash
#SBATCH --job-name=e_sp_zs_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=eval_spider_zero_from_instruct_%j.out
#SBATCH --error=eval_spider_zero_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Zero-shot Spider eval for 3 Group A from-instruct adapters (cross-benchmark transfer).
# Walltime ~3-5h (Spider ~1034 examples, shorter schemas than BIRD).
# Output: results/tables/e1_spider_lora_from_instruct.csv  (3 rows)

python3 scripts/run_spider_with_bird_lora.py \
    --model gpt-neo-1.3b,phi-1.5,pythia-2.8b \
    --suffix=-from-instruct \
    --output results/tables/e1_spider_lora_from_instruct.csv

echo "Zero-shot Spider from-instruct complete."
