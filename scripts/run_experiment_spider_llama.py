"""
Experiment runner for Spider LLaMa: llama-3.1-8b

Usage:
    python scripts/run_experiment_spider_llama.py
    python scripts/run_experiment_spider_llama.py --limit 50
    python scripts/run_experiment_spider_llama.py --offset 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

MODELS = ["llama-3.1-8b"]
BENCHMARK = "spider"
EXPERIMENT = "E1"


def parse_args():
    parser = argparse.ArgumentParser(description="Run Spider experiment LLaMa")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit examples per run (for testing)",
    )
    parser.add_argument(
        "--offset", type=int, default=None,
        help="Skip first N examples (for dataset sharding)",
    )
    parser.add_argument(
        "--plan", type=str, default="experiments/experiment_plan.yaml",
        help="Path to experiment plan YAML",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    logger.info(f"Running {EXPERIMENT} — Spider LLaMa: {MODELS}")

    models = resolve_models(plan, ",".join(MODELS))
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    all_results = []
    for mcfg in models:
        res = run_single(
            mcfg, BENCHMARK, split, "zero_shot", plan,
            limit=args.limit, offset=args.offset,
        )
        all_results.append(res)

    _save_summary_csv(all_results, "results/tables/e1_spider_llama_comparison.csv")
    logger.info("Spider LLaMa complete!")


if __name__ == "__main__":
    main()
