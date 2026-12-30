#!/bin/bash
#SBATCH --job-name=e_sp_cot_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=eval_spider_cot_from_instruct_%j.out
#SBATCH --error=eval_spider_cot_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Chain-of-thought Spider eval for 3 Group A from-instruct adapters.
# Walltime ~3-5h.
# Output: results/tables/e2_chain_of_thought_spider_from_instruct.csv  (3 rows)

python3 scripts/run_e2_lora_from_instruct.py \
    --strategy chain_of_thought --benchmark spider

echo "Chain-of-thought Spider from-instruct complete."
