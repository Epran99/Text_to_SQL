#!/bin/bash
# ============================================================
#  submit_all.sh — Submit ALL experiment jobs to SLURM
#
#  This submits E1 (8 models × 3 benchmarks) and E2 (8 models)
#  as separate jobs so they can run in parallel across GPUs.
#  E3-E6 analysis is submitted as a dependency (runs after all
#  inference jobs complete).
#
#  Usage:
#    bash jobs/submit_all.sh           # submit everything
#    bash jobs/submit_all.sh --e1      # E1 only
#    bash jobs/submit_all.sh --e2      # E2 only
#    bash jobs/submit_all.sh --dry-run # preview commands
# ============================================================

set -e

PROJECT_DIR="$HOME/text_sql"
cd "$PROJECT_DIR"

# ---- Configuration ----
MODELS=(
    "gpt-neo-1.3b"
    "phi-1.5"
    "pythia-2.8b"
    "open-llama-3b"
    "tinyllama-1.1b"
    "gemma-2b"
    "phi-3-3.8b"
    "zephyr-7b"
)

BENCHMARKS=("spider" "bird" "wikisql")

# ---- Parse arguments ----
RUN_E1=true
RUN_E2=true
DRY_RUN=false

for arg in "$@"; do
    case $arg in
        --e1)       RUN_E1=true; RUN_E2=false ;;
        --e2)       RUN_E1=false; RUN_E2=true ;;
        --dry-run)  DRY_RUN=true ;;
    esac
done

# ---- Ensure directories exist ----
mkdir -p experiments/logs results/predictions results/tables results/figures

echo "============================================================"
echo "  Text-to-SQL SLM Study — Job Submission"
echo "  Models:     ${#MODELS[@]}"
echo "  Benchmarks: ${#BENCHMARKS[@]}"
echo "  Dry run:    $DRY_RUN"
echo "============================================================"
echo ""

# Collect job IDs for dependency tracking
E1_JOB_IDS=()
E2_JOB_IDS=()

# ============================================================
#  E1: Main Benchmark Comparison
#  Submit one job per (model × benchmark) = 24 jobs
# ============================================================
if [ "$RUN_E1" = true ]; then
    echo "--- E1: Submitting benchmark comparison jobs ---"
    echo ""

    for MODEL in "${MODELS[@]}"; do
        for BENCH in "${BENCHMARKS[@]}"; do
            CMD="sbatch jobs/e1_single.sh $MODEL $BENCH"

            if [ "$DRY_RUN" = true ]; then
                echo "  [DRY] $CMD"
            else
                JOB_OUTPUT=$($CMD)
                JOB_ID=$(echo "$JOB_OUTPUT" | awk '{print $NF}')
                E1_JOB_IDS+=("$JOB_ID")
                echo "  Submitted E1: $MODEL × $BENCH → Job $JOB_ID"
            fi
        done
    done

    echo ""
    echo "  E1 total: ${#MODELS[@]} × ${#BENCHMARKS[@]} = $((${#MODELS[@]} * ${#BENCHMARKS[@]})) jobs"
    echo ""
fi

# ============================================================
#  E2: Prompting Strategy Ablation
#  Submit one job per model = 8 jobs (each runs 3 strategies)
# ============================================================
if [ "$RUN_E2" = true ]; then
    echo "--- E2: Submitting prompting ablation jobs ---"
    echo ""

    for MODEL in "${MODELS[@]}"; do
        CMD="sbatch jobs/e2_run_model.sh $MODEL"

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY] $CMD"
        else
            JOB_OUTPUT=$($CMD)
            JOB_ID=$(echo "$JOB_OUTPUT" | awk '{print $NF}')
            E2_JOB_IDS+=("$JOB_ID")
            echo "  Submitted E2: $MODEL → Job $JOB_ID"
        fi
    done

    echo ""
    echo "  E2 total: ${#MODELS[@]} jobs"
    echo ""
fi

# ============================================================
#  E3–E6: Post-hoc Analysis (depends on E1 + E2)
# ============================================================
ALL_JOB_IDS=("${E1_JOB_IDS[@]}" "${E2_JOB_IDS[@]}")

if [ ${#ALL_JOB_IDS[@]} -gt 0 ]; then
    # Build dependency string (afterok:id1:id2:...)
    DEP_STR=$(IFS=:; echo "${ALL_JOB_IDS[*]}")

    echo "--- E3–E6: Submitting analysis job (after inference completes) ---"
    CMD="sbatch --dependency=afterany:$DEP_STR jobs/e3_e6_analysis.sh"

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY] $CMD"
    else
        JOB_OUTPUT=$($CMD)
        JOB_ID=$(echo "$JOB_OUTPUT" | awk '{print $NF}')
        echo "  Submitted analysis → Job $JOB_ID (depends on ${#ALL_JOB_IDS[@]} jobs)"
    fi
    echo ""
fi

# ============================================================
#  Summary
# ============================================================
TOTAL=$((${#E1_JOB_IDS[@]} + ${#E2_JOB_IDS[@]}))

echo "============================================================"
echo "  Submission Summary"
echo "  E1 jobs: ${#E1_JOB_IDS[@]}"
echo "  E2 jobs: ${#E2_JOB_IDS[@]}"
echo "  Analysis: 1 (dependency job)"
echo "  Total: $((TOTAL + 1)) jobs submitted"
echo ""
echo "  Monitor with:  squeue -u \$USER"
echo "  Cancel all:    scancel -u \$USER"
echo "  View logs:     tail -f experiments/logs/e1_*.out"
echo "============================================================"
