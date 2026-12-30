#!/bin/bash
#SBATCH --job-name=rl_ss_tinyllama
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_synsql_tinyllama_%j.out
#SBATCH --error=rl_synsql_tinyllama_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 3 of the SLM-SQL pipeline for tinyllama: GRPO RL post-training on top of
# the Group B SynSQL-SFT adapter (src/models/synsql-lora-tinyllama/).
#
# Input:  src/models/synsql-lora-tinyllama/
# Output: src/models/synsql-lora-tinyllama-rl/
#
# CRITICAL: --prompt_format=synsql matches the SynSQL training format
# (Task Overview ... ### Response: <think>...<answer>SQL</answer>). The
# sql_execution_reward function now extracts SQL from <answer> tags, so the
# reward correctly grades the model's actual SQL output (not the <think>).

python3 scripts/run_grpo_sql.py \
    --model tinyllama \
    --sft_adapter src/models/synsql-lora-tinyllama \
    --output_prefix synsql-lora- \
    --output_suffix=-rl \
    --prompt_format synsql \
    --max_examples 1500 \
    --num_generations 4 \
    --num_train_epochs 1 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --beta 0.04
