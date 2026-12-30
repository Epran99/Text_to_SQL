#!/bin/bash
#SBATCH --job-name=ev_ss_a_spider
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=eval_synsql_groupa_spider_%j.out
#SBATCH --error=eval_synsql_groupa_spider_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Group A from-instruct SynSQL adapters on Spider dev. 2048-ctx -> mnt=512.
# Uses strategy=synsql_zero_shot (matches SynSQL training format) + <answer>
# extraction in slm_wrapper. Adapters missing on disk are logged and skipped,
# so this is safe to submit before all models finish training.
python3 scripts/run_synsql_eval.py \
    --benchmark spider \
    --model "gpt-neo-1.3b,phi-1.5,pythia-2.8b" \
    --suffix "-from-instruct" \
    --max_new_tokens 512
