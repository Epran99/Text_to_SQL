#!/bin/bash
#SBATCH --job-name=csc_pythia
#SBATCH --partition=l4
#SBATCH --exclude=ailab-l4-04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=csc_pythia_%j.out
#SBATCH --error=csc_pythia_%j.err

cd $SLURM_SUBMIT_DIR
source venv/bin/activate
[ -f .env ] && source .env

# Stage 4 (CSC inference) of the Group A SLM-SQL pipeline for pythia-2.8B.
#   Input adapter : src/models/synsql-lora-pythia-from-instruct-rl  (GRPO policy)
#   Merge model   : cycloneboy/CscSQL-Merge-Qwen2.5-Coder-3B-Instruct (public,
#                   ~6 GB, auto-downloads on first run; compute nodes have net)
#   Output        : results/predictions/pythia-2.8b_<bench>_csc_*.json
#                   results/tables/csc_<bench>_synsql-from-instruct-rl.csv
#
# CSC = sample N=8 candidates (T=0.8) from the policy -> execution-result voting
# picks the top-2 drafts -> merge model revises (M=8, T=0.8) -> self-consistency
# picks the final SQL. Candidate + merge models are loaded sequentially (one in
# VRAM at a time). Merge template is the verbatim CSC-SQL format in
# scripts/run_csc_inference.py.
#
# --candidate_batch_size 4: pythia is the largest Group A model (2.8B, 2048-ctx);
# the SynSQL eval ran it at batch_size 1 to avoid OOM. 4 with the smaller 512-tok
# CSC candidate budget is a safe middle ground -- drop to 2 or 1 if it OOMs.
#
# GATED: needs src/models/synsql-lora-pythia-from-instruct-rl/adapter_config.json
# (the Stage-3 GRPO -rl adapter). The script skips with a clear error if it's not
# there yet, so this is safe to submit early.
#
# BENCHMARK: defaults to BIRD (where GRPO trained). For Spider:
#   sbatch --export=ALL,CSC_BENCH=spider jobs/csc_pythia.sh
#
# SMOKE TEST FIRST (validates the merge-model format end-to-end on 16 examples):
#   python3 scripts/run_csc_inference.py --benchmark bird \
#       --model "pythia-2.8b" --suffix "from-instruct-rl" \
#       --candidate_batch_size 4 --limit 16
#
# WALLTIME: 2.8B at batch 4 is the slowest Group A model; BIRD dev may exceed one
# 12 h segment.
# Overruns are handled automatically by the resume-chaining block below (the
# job resubmits and continues from the per-example checkpoints) -- no manual
# sharding needed. To cut cost you can still drop to --n_candidates 4 --n_merge 4
# (CSC-SQL ablations keep most of the gain at n=4).

BENCH="${CSC_BENCH:-bird}"

# --- resume chaining (survive the 12 h walltime) ------------------------------
# CSC over a full dev set (~16x a greedy pass) can exceed one 12 h slot. We give
# python an 11.5 h inner budget; if it is still running at that point `timeout`
# sends SIGTERM (then SIGKILL 60 s later) and we resubmit THIS job. The resubmit
# RESUMES from the per-example checkpoints the script appends under
# results/predictions/checkpoints/ (candidate + merge phases independently; a
# phase whose every example is already cached is skipped without loading its
# model). A clean finish exits 0 and does NOT resubmit; a real crash (any other
# non-zero rc) does NOT resubmit either, so a broken run can't loop forever.
# CSC_MAX_SEGMENTS (default 8) is a final backstop against a stalled run.
#   Spider + chaining:  sbatch --export=ALL,CSC_BENCH=spider jobs/csc_pythia.sh
JOB_FILE="jobs/csc_pythia.sh"
INNER_TIMEOUT="${CSC_INNER_TIMEOUT:-11.5h}"
MAX_SEGMENTS="${CSC_MAX_SEGMENTS:-8}"
SEG="${CSC_SEGMENT:-1}"
echo "[csc] segment ${SEG}/${MAX_SEGMENTS}  bench=${BENCH}  inner_timeout=${INNER_TIMEOUT}"

timeout --signal=TERM --kill-after=60 "$INNER_TIMEOUT" \
    python3 scripts/run_csc_inference.py \
        --benchmark "$BENCH" \
        --model "pythia-2.8b" \
        --suffix "from-instruct-rl" \
        --candidate_batch_size 4
RC=$?

if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
    if [ "$SEG" -ge "$MAX_SEGMENTS" ]; then
        echo "[csc] hit walltime at segment ${SEG} (=MAX_SEGMENTS); NOT resubmitting." >&2
        exit 1
    fi
    echo "[csc] inner timeout (rc=${RC}) -> resubmitting to resume (segment $((SEG+1)))."
    sbatch --export=ALL,CSC_BENCH="$BENCH",CSC_SEGMENT="$((SEG+1))",CSC_MAX_SEGMENTS="$MAX_SEGMENTS",CSC_INNER_TIMEOUT="$INNER_TIMEOUT" "$JOB_FILE"
    exit 0
fi
exit "$RC"
