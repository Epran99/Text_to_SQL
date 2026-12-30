"""
Experiment runner for BIRD — Qwen2.5-Coder-7B-Instruct, few-shot.

Twin of run_bird_fewshot_llama.py for the second LLM baseline. Kept as a
separate runner (rather than reusing the llama script with --model) so it writes
its own summary CSV and cannot clobber e2_few_shot_bird_llama.csv -- _save_summary_csv
overwrites the target with only the results it is handed.

Fills the one missing cell vs Llama-3.1-8B in the E2 BIRD strategy sweep.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv, _load_few_shot_examples
from src.utils.logger import setup_logger

ALL_MODELS = ["qwen2.5-coder-7b"]
BENCHMARK = "bird"
STRATEGY = "few_shot"

def parse_args():
    parser = argparse.ArgumentParser(description="Run Qwen2.5-Coder-7B on BIRD (few-shot)")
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
    logger.info(f"Running E2 — BIRD few-shot: {model_ids}")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][BENCHMARK]["eval_split"]
    few_shot_ex = _load_few_shot_examples(BENCHMARK, n=3)

    all_results = []
    for mcfg in models:
        res = run_single(
            mcfg, BENCHMARK, split, STRATEGY, plan,
            limit=args.limit, offset=args.offset, few_shot_examples=few_shot_ex
        )
        all_results.append(res)

    _save_summary_csv(all_results, f"results/tables/e2_few_shot_{BENCHMARK}_qwencoder7.csv")
    logger.info("BIRD few-shot Qwen2.5-Coder experiment complete!")

if __name__ == "__main__":
    main()
