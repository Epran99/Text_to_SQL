"""
Generic runner for E2 prompting-strategy baselines (no LoRA).

Runs (model_list × benchmark × strategy) combinations using shared helpers
from run_experiment.py.

Usage:
    python scripts/run_e2_baselines.py --strategy few_shot --benchmark bird
    python scripts/run_e2_baselines.py --strategy chain_of_thought --benchmark spider \\
        --model qwen2.5-1.5b,qwen2.5-3b,smollm2-1.7b,qwen2.5-coder-7b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import (
    load_plan,
    resolve_models,
    run_single,
    _save_summary_csv,
    _load_few_shot_examples,
)
from src.utils.logger import setup_logger


# Default: the 4 newly added models (3 SLMs + 1 LLM) for E2 ablation.
DEFAULT_MODELS = [
    "qwen2.5-1.5b",
    "qwen2.5-3b",
    "smollm2-1.7b",
    "qwen2.5-coder-7b",
]


def parse_args():
    p = argparse.ArgumentParser(description="E2 prompting-strategy baseline runner")
    p.add_argument("--strategy", required=True, choices=["few_shot", "chain_of_thought"])
    p.add_argument("--benchmark", required=True, choices=["bird", "spider"])
    p.add_argument("--model", default=None,
                   help="Comma-separated model ids (default: 4 new models)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=None)
    p.add_argument("--plan", default="experiments/experiment_plan.yaml")
    p.add_argument("--n_shots", type=int, default=3,
                   help="Number of in-context examples for few_shot (default 3)")
    p.add_argument("--suffix", default="_new4",
                   help="Output CSV suffix. Default '_new4' keeps backwards-compat "
                        "with prior runs. Use '_llm' (or similar) when running a "
                        "different model set so the output doesn't overwrite.")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(DEFAULT_MODELS)
    logger.info(f"E2 {args.strategy} on {args.benchmark} for: {model_ids}")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][args.benchmark]["eval_split"]

    few_shot_ex = None
    if args.strategy == "few_shot":
        few_shot_ex = _load_few_shot_examples(args.benchmark, n=args.n_shots)

    all_results = []
    for mcfg in models:
        res = run_single(
            mcfg, args.benchmark, split, args.strategy, plan,
            limit=args.limit, offset=args.offset,
            few_shot_examples=few_shot_ex,
        )
        all_results.append(res)

    out_csv = f"results/tables/e2_{args.strategy}_{args.benchmark}{args.suffix}.csv"
    _save_summary_csv(all_results, out_csv)
    logger.info(f"Done. Summary -> {out_csv}")


if __name__ == "__main__":
    main()
