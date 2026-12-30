"""
Experiment runner for Spider — Llama-3.1-8B-Instruct, CoT.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

ALL_MODELS = ["llama-3.1-8b"]
BENCHMARK = "spider"
STRATEGY = "cot"

def parse_args():
    parser = argparse.ArgumentParser(description="Run Llama-3.1-8B on Spider (CoT)")
    parser.add_argument("--model", type=str, default=None, help="Filter by model id(s)")
    parser.add_argument("--limit", type=int, default=None, help="Limit examples")
    parser.add_argument("--offset", type=int, default=None, help="Skip examples")
    parser.add_argument("--plan", type=str, default="experiments/experiment_plan.yaml", help="Path to plan")
    return parser.parse_args()

def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)
    model_ids = args.model if args.model else ",".join(ALL_MODELS)
    logger.info(f"Running E3 — Spider CoT: {model_ids}")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    all_results = []
    for mcfg in models:
        res = run_single(
            mcfg, BENCHMARK, split, STRATEGY, plan,
            limit=args.limit, offset=args.offset
        )
        all_results.append(res)

    _save_summary_csv(all_results, f"results/tables/e3_{STRATEGY}_{BENCHMARK}_llama.csv")
    logger.info("Spider CoT Llama experiment complete!")

if __name__ == "__main__":
    main()
