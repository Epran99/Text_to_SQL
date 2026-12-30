#!/bin/bash
#SBATCH --job-name=rl_ss_phi3
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=rl_synsql_phi3_%j.out
#SBATCH --error=rl_synsql_phi3_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 3 of the SLM-SQL pipeline for phi3: GRPO RL post-training on top of
# the Group B SynSQL-SFT adapter (src/models/synsql-lora-phi3/).
#
# Input:  src/models/synsql-lora-phi3/
# Output: src/models/synsql-lora-phi3-rl/
#
# CRITICAL: --prompt_format=synsql matches the SynSQL training format
# (Task Overview ... ### Response: <think>...<answer>SQL</answer>). The
# sql_execution_reward function now extracts SQL from <answer> tags, so the
# reward correctly grades the model's actual SQL output (not the <think>).

# --- resume chaining (survive the 12 h walltime) ------------------------------
# GRPO on phi3 (3.8B, 4096-ctx) can take ~18-30 h -- more than one 12 h slot. We
# give python an 11.5 h inner budget; if it is still training at that point
# `timeout` sends SIGTERM (then SIGKILL 60 s later) and we resubmit THIS job. The
# resubmit RESUMES because run_grpo_sql.py is passed --resume, which auto-detects
# the latest checkpoint-*/ under src/models/synsql-lora-phi3-rl and continues
# from it (losing at most one save_steps interval). A clean finish exits 0 and
# does NOT resubmit; a real crash (any other non-zero rc) does NOT resubmit
# either, so a broken run can't loop forever. RL_MAX_SEGMENTS (default 6) is a
# final backstop against a stalled run.
JOB_FILE="jobs/rl_synsql_phi3.sh"
INNER_TIMEOUT="${RL_INNER_TIMEOUT:-11.5h}"
MAX_SEGMENTS="${RL_MAX_SEGMENTS:-6}"
SEG="${RL_SEGMENT:-1}"
echo "[rl] segment ${SEG}/${MAX_SEGMENTS}  inner_timeout=${INNER_TIMEOUT}"

timeout --signal=TERM --kill-after=60 "$INNER_TIMEOUT" \
    python3 scripts/run_grpo_sql.py \
        --model phi3 \
        --sft_adapter src/models/synsql-lora-phi3 \
        --output_prefix synsql-lora- \
        --output_suffix=-rl \
        --prompt_format synsql \
        --max_examples 1500 \
        --num_generations 4 \
        --num_train_epochs 1 \
        --learning_rate 5e-6 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --beta 0.04 \
        --resume
RC=$?

if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
    if [ "$SEG" -ge "$MAX_SEGMENTS" ]; then
        echo "[rl] hit walltime at segment ${SEG} (=MAX_SEGMENTS); NOT resubmitting." >&2
        exit 1
    fi
    echo "[rl] inner timeout (rc=${RC}) -> resubmitting to resume (segment $((SEG+1)))."
    sbatch --export=ALL,RL_SEGMENT="$((SEG+1))",RL_MAX_SEGMENTS="$MAX_SEGMENTS",RL_INNER_TIMEOUT="$INNER_TIMEOUT" "$JOB_FILE"
    exit 0
fi
exit "$RC"
