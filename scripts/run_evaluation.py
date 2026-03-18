"""
Evaluation script — compute metrics on saved predictions.

Usage:
    python scripts/run_evaluation.py --predictions results/predictions/phi-3_spider_zero_shot.json \
                                     --benchmark spider
"""

import argparse
import json
from pathlib import Path

from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_metrics, exact_match, is_valid_sql
from src.utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL predictions")
    parser.add_argument(
        "--predictions", type=str, required=True,
        help="Path to predictions JSON file",
    )
    parser.add_argument(
        "--benchmark", type=str, default="spider",
        choices=["spider", "bird", "wikisql"],
        help="Benchmark dataset used",
    )
    parser.add_argument(
        "--data_dir", type=str, default="data/raw",
        help="Base data directory",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save evaluation results (optional)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()

    # Load predictions
    pred_path = Path(args.predictions)
    if not pred_path.exists():
        logger.error(f"Predictions file not found: {pred_path}")
        return

    with open(pred_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    predictions = data.get("predictions", [])
    logger.info(
        f"Loaded {len(predictions)} predictions from {pred_path.name}"
    )

    # Compute metrics
    db_base_path = f"{args.data_dir}/{args.benchmark}/database"
    metrics = compute_metrics(predictions, db_base_path)

    # Print results
    print("\n" + "=" * 60)
    print(f"  Model:     {data.get('model', 'unknown')}")
    print(f"  Benchmark: {data.get('benchmark', 'unknown')}")
    print(f"  Strategy:  {data.get('prompt_strategy', 'unknown')}")
    print(f"  Examples:  {metrics.get('total_examples', 0)}")
    print("=" * 60)
    print(f"  Execution Accuracy: {metrics['execution_accuracy']:.4f}")
    print(f"  Exact Match:        {metrics['exact_match']:.4f}")
    print(f"  Valid SQL Rate:     {metrics['valid_sql_rate']:.4f}")
    print("=" * 60 + "\n")

    # Per-difficulty breakdown (if available)
    difficulty_groups: dict[str, list] = {}
    for pred in predictions:
        diff = pred.get("difficulty", "unknown")
        difficulty_groups.setdefault(diff, []).append(pred)

    if len(difficulty_groups) > 1:
        print("Per-Difficulty Breakdown:")
        print("-" * 60)
        for diff, group in sorted(difficulty_groups.items()):
            diff_metrics = compute_metrics(group, db_base_path)
            print(
                f"  {diff:12s} | "
                f"EX: {diff_metrics['execution_accuracy']:.4f} | "
                f"EM: {diff_metrics['exact_match']:.4f} | "
                f"n={len(group)}"
            )
        print("-" * 60 + "\n")

    # Save evaluation results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        eval_results = {
            **data,
            "metrics": metrics,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, indent=2, ensure_ascii=False)
        logger.info(f"Evaluation results saved to {output_path}")


if __name__ == "__main__":
    main()
