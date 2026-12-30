#!/bin/bash
#SBATCH --job-name=rl_ss_phi15_fi
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_synsql_phi15_from_instruct_%j.out
#SBATCH --error=rl_synsql_phi15_from_instruct_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 3 of the Group A SLM-SQL pipeline for phi-1.5 (1.5B):
#   Stage 1  instruct-lora-phi15                  (instruction tuning)
#   Stage 2  synsql-lora-phi15-from-instruct      (SynSQL-Think-916k SFT)
#   Stage 3  synsql-lora-phi15-from-instruct-rl   (GRPO RL, this job)
#
# Input:  src/models/synsql-lora-phi15-from-instruct/
# Output: src/models/synsql-lora-phi15-from-instruct-rl/
#
# GATED: needs src/models/synsql-lora-phi15-from-instruct/adapter_config.json,
# which only lands when the Stage 2 SynSQL SFT finishes (still in flight). Do not
# submit until that adapter is complete.
#
# CRITICAL: --prompt_format=synsql matches the SynSQL training format
# (Task Overview ... ### Response: <think>...</think><answer>SQL</answer>), and
# sql_execution_reward extracts SQL from <answer> tags to grade it correctly.
#
# Length tuning for this 2048-ctx model (first run = job 862438, overflowed 2048
# [2052>2048]):
#   --max_completion_length 512  budget for <think>+<answer>, matches the Group A
#                                eval budget (512). The prompt is filtered to
#                                <=1024 tok in build_rl_dataset, so 1024+512=1536
#                                < 2048 -- overflow fixed regardless of TRL version.
# RESUME CHAINING: the full 1500-example run (~750 steps) may not fit one 12h
# segment, so --resume continues from the latest checkpoint-*/ in the output dir.
# Just re-sbatch this same job until adapter_config.json appears in
# src/models/synsql-lora-phi15-from-instruct-rl/ (1-2 segments expected).
# BEFORE the first fixed run, clear the broken job-862438 checkpoints:
#   rm -rf src/models/synsql-lora-phi15-from-instruct-rl

python3 scripts/run_grpo_sql.py \
    --model phi15 \
    --sft_adapter src/models/synsql-lora-phi15-from-instruct \
    --output_prefix synsql-lora- \
    --output_suffix=-from-instruct-rl \
    --prompt_format synsql \
    --max_examples 1500 \
    --max_completion_length 512 \
    --num_generations 4 \
    --num_train_epochs 1 \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --beta 0.04 \
    --resume
