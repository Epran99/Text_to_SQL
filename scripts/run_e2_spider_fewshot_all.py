"""
Experiment 2 (Few-Shot) runner for Spider — all 6 SLMs

Usage:
    python scripts/run_e2_spider_fewshot_all.py
    python scripts/run_e2_spider_fewshot_all.py --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv, _load_few_shot_examples
from src.utils.logger import setup_logger

MODELS = [
    "tinyllama-1.1b",
    "gpt-neo-1.3b",
    "phi-1.5",
    "gemma-2b",
    "pythia-2.8b",
    "phi-3-3.8b",
]

BENCHMARK = "spider"
STRATEGY = "few_shot"


def parse_args():
    parser = argparse.ArgumentParser(description="Run Spider few-shot for all 6 small models")
    parser.add_argument(
        "--model", type=str, default=None,
        help="Filter by model id(s), comma-separated (default: all 6)",
    )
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

    model_ids = args.model if args.model else ",".join(MODELS)
    logger.info(f"Running E2_few_shot — Spider all models: {model_ids}")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    # Load 3 examples for few-shot from the training set
    few_shot_ex = _load_few_shot_examples(BENCHMARK, n=3)

    all_results = []
    for mcfg in models:
        res = run_single(
            mcfg, BENCHMARK, split, STRATEGY, plan,
            limit=args.limit, offset=args.offset, few_shot_examples=few_shot_ex
        )
        all_results.append(res)

    _save_summary_csv(all_results, "results/tables/e2_fewshot_spider_all.csv")
    logger.info("Spider few-shot all models complete!")


if __name__ == "__main__":
    main()
