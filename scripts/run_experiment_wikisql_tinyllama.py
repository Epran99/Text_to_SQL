"""
Experiment runner for WikiSQL — tinyllama-1.1b only.

Usage:
    python scripts/run_experiment_wikisql_tinyllama.py
    python scripts/run_experiment_wikisql_tinyllama.py --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

MODELS = ["tinyllama-1.1b"]
BENCHMARK = "wikisql"


def parse_args():
    parser = argparse.ArgumentParser(description="Run WikiSQL — tinyllama-1.1b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=None)
    parser.add_argument("--plan", type=str, default="experiments/experiment_plan.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    logger.info(f"Running E1 — WikiSQL: {MODELS}")
    models = resolve_models(plan, ",".join(MODELS))
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    all_results = []
    for mcfg in models:
        res = run_single(mcfg, BENCHMARK, split, "zero_shot", plan,
                         limit=args.limit, offset=args.offset)
        all_results.append(res)

    _save_summary_csv(all_results, "results/tables/e1_wikisql.csv")
    logger.info("WikiSQL tinyllama-1.1b complete!")


if __name__ == "__main__":
    main()
