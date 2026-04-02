#!/bin/bash
# ============================================================
#  check_progress.sh — Monitor experiment progress
#
#  Usage:
#    bash jobs/check_progress.sh
# ============================================================

PROJECT_DIR="$HOME/text_sql"
PRED_DIR="$PROJECT_DIR/results/predictions"

echo "============================================================"
echo "  Experiment Progress — $(date)"
echo "============================================================"
echo ""

# SLURM queue
echo "--- Active/Pending Jobs ---"
squeue -u "$USER" -o "%.8i %.12j %.8T %.10M %.6D %R" 2>/dev/null || echo "  (squeue not available)"
echo ""

# Count completed results
echo "--- Completed Runs ---"
if [ -d "$PRED_DIR" ]; then
    TOTAL_FILES=$(find "$PRED_DIR" -name "*.json" | wc -l)
    echo "  Total prediction files: $TOTAL_FILES"
    echo ""

    # E1 results (zero_shot)
    echo "  E1 (zero_shot):"
    for BENCH in spider bird wikisql; do
        COUNT=$(find "$PRED_DIR" -name "*_${BENCH}_zero_shot_*.json" | wc -l)
        echo "    $BENCH: $COUNT models"
    done
    echo ""

    # E2 results (Spider, all strategies)
    echo "  E2 (Spider prompting ablation):"
    for STRAT in zero_shot few_shot chain_of_thought; do
        COUNT=$(find "$PRED_DIR" -name "*_spider_${STRAT}_*.json" | wc -l)
        echo "    $STRAT: $COUNT models"
    done
    echo ""

    # Analysis tables
    echo "  Analysis tables:"
    for TABLE in e1_main_comparison e2_prompting_ablation e3_difficulty_breakdown e4_scaling_data e5_base_vs_instruct e6_error_distribution e7_computational_cost; do
        if [ -f "$PROJECT_DIR/results/tables/${TABLE}.csv" ]; then
            echo "    ✓ ${TABLE}.csv"
        else
            echo "    ✗ ${TABLE}.csv (not yet)"
        fi
    done
else
    echo "  No predictions yet."
fi

echo ""

# Recent log tails
echo "--- Recent Log Output (last 5 lines each) ---"
for LOG in $(ls -t "$PROJECT_DIR/experiments/logs/"*.out 2>/dev/null | head -3); do
    echo "  [$LOG]"
    tail -5 "$LOG" 2>/dev/null | sed 's/^/    /'
    echo ""
done

echo "============================================================"
