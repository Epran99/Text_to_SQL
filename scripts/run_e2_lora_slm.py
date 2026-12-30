"""
E2 prompting-strategy eval for the SIX instruct SLMs WITH their BIRD-SFT LoRA
adapters applied -- the SLM twin of run_e2_lora_llm.py.

Fills the fine-tuned few-shot / CoT cells for the instruct SLMs, which previously
had LoRA *zero-shot* only (in e1_bird_lora.csv). For a single --model it runs the
full 2x2 grid (few_shot / chain_of_thought  x  bird / spider) and writes ONE
per-model CSV, so six of these can run in parallel without clobbering a shared
summary file. Results are merged into the standard e2_{strategy}_{benchmark}_lora_slm.csv
tables afterward.

Research question: does in-context prompting still help once an SLM is
task-specifically fine-tuned, or has the SFT already saturated it? (The LLM twin
showed prompting *hurts* a fine-tuned model -- zero-shot is best post-SFT.)

Usage:
    python scripts/run_e2_lora_slm.py --model gemma-2b           # full grid, 1 model
    python scripts/run_e2_lora_slm.py                            # all six, sequential
    python scripts/run_e2_lora_slm.py --model phi-3-3.8b --benchmark bird --strategy few_shot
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

# The six instruct SLMs.
ALL_MODELS = [
    "tinyllama-1.1b",
    "gemma-2b",
    "qwen2.5-1.5b",
    "smollm2-1.7b",
    "qwen2.5-3b",
    "phi-3-3.8b",
]

# Model id -> short dir name. Full adapter path: src/models/bird-lora-{short}/
LORA_SHORTNAME = {
    "tinyllama-1.1b": "tinyllama",
    "gemma-2b":       "gemma",
    "qwen2.5-1.5b":   "qwen15",
    "smollm2-1.7b":   "smollm2",
    "qwen2.5-3b":     "qwen3",
    "phi-3-3.8b":     "phi3",
}

ADAPTER_ROOT = "src/models"
ADAPTER_PREFIX = "bird-lora-"

STRATEGIES = ["few_shot", "chain_of_thought"]
BENCHMARKS = ["bird", "spider"]


def parse_args():
    p = argparse.ArgumentParser(
        description="E2 prompting-strategy eval for instruct-SLM BIRD-SFT adapters."
    )
    p.add_argument("--model", default=None,
                   help="Comma-separated model ids (default: all six SLMs).")
    p.add_argument("--strategy", default=None, choices=STRATEGIES,
                   help="Restrict to one strategy (default: both).")
    p.add_argument("--benchmark", default=None, choices=BENCHMARKS,
                   help="Restrict to one benchmark (default: both).")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=None)
    p.add_argument("--plan", default="experiments/experiment_plan.yaml")
    p.add_argument("--n_shots", type=int, default=3,
                   help="Number of in-context examples for few_shot (default 3).")
    p.add_argument("--output", default=None,
                   help="Output CSV. Default: results/tables/e2_lora_slm_{short}.csv "
                        "for a single --model, else results/tables/e2_lora_slm.csv")
    return p.parse_args()


def _default_output(args) -> str:
    if args.model and "," not in args.model:
        short = LORA_SHORTNAME.get(args.model.strip(), args.model.strip())
        return f"results/tables/e2_lora_slm_{short}.csv"
    return "results/tables/e2_lora_slm.csv"


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(ALL_MODELS)
    models = resolve_models(plan, model_ids)
    strategies = [args.strategy] if args.strategy else STRATEGIES
    benchmarks = [args.benchmark] if args.benchmark else BENCHMARKS
    out_csv = args.output or _default_output(args)

    logger.info(
        f"E2 LoRA-SLM grid: models={model_ids} strategies={strategies} "
        f"benchmarks={benchmarks} -> {out_csv}"
    )

    all_results = []
    for benchmark in benchmarks:
        split = plan["benchmarks"][benchmark]["eval_split"]
        for strategy in strategies:
            few_shot_ex = (
                _load_few_shot_examples(benchmark, n=args.n_shots)
                if strategy == "few_shot" else None
            )
            for mcfg in models:
                base_id = mcfg["id"]
                if base_id not in LORA_SHORTNAME:
                    logger.warning(
                        f"Skipping {base_id}: not one of the six instruct SLMs "
                        f"({sorted(LORA_SHORTNAME)})."
                    )
                    continue
                lora_path = f"{ADAPTER_ROOT}/{ADAPTER_PREFIX}{LORA_SHORTNAME[base_id]}"
                if not Path(lora_path).exists():
                    logger.error(f"Adapter not found: {lora_path} -- skipping {base_id}.")
                    continue

                res = run_single(
                    mcfg, benchmark, split, strategy, plan,
                    limit=args.limit, offset=args.offset,
                    lora_path=lora_path,
                    few_shot_examples=few_shot_ex,
                )
                all_results.append(res)
                # Incremental save: persist after each cell so a walltime cutoff
                # never loses already-finished (model, strategy, benchmark) cells.
                _save_summary_csv(all_results, out_csv)
                logger.info(
                    f"  [{benchmark}/{strategy}/{base_id}] saved ({len(all_results)} rows)"
                )

    logger.info(f"Done. Summary -> {out_csv} ({len(all_results)} rows)")


if __name__ == "__main__":
    main()
