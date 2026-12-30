"""
E2 prompting-strategy eval for the 2 LLM baselines WITH their BIRD-SFT LoRA
adapters applied.

This fills the gap between:
  - `run_e2_baselines.py`     -- few-shot / CoT on base models (no adapter)
  - `run_bird_lora_llm.py`    -- zero-shot LoRA eval on the BIRD-SFT adapters
This script loads BIRD-SFT adapter AND applies few-shot or CoT prompting.

It's a parallel to `run_e2_instruct_lora.py` (which does the same thing for
Group A's Stage 1 adapters), restricted to the 2 LLMs and using the
`bird-lora-` adapter prefix.

Research question this supports: does in-context prompting still help once a
model is task-specifically fine-tuned, or has the SFT already saturated what
in-context examples could teach?

Usage:
    python scripts/run_e2_lora_llm.py --strategy few_shot --benchmark bird
    python scripts/run_e2_lora_llm.py --strategy chain_of_thought --benchmark spider
    python scripts/run_e2_lora_llm.py --strategy few_shot --benchmark bird --model llama-3.1-8b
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

# The 2 LLM baselines for RQ5 (SLM-vs-LLM gap under identical pipeline).
ALL_MODELS = [
    "llama-3.1-8b",
    "qwen2.5-coder-7b",
]

# Map model id -> short directory name. Full adapter path:
# src/models/bird-lora-{short}/
LORA_SHORTNAME = {
    "llama-3.1-8b":     "llama",
    "qwen2.5-coder-7b": "qwencoder7",
}

ADAPTER_ROOT = "src/models"
ADAPTER_PREFIX = "bird-lora-"


def parse_args():
    p = argparse.ArgumentParser(
        description="E2 prompting-strategy eval for LLM BIRD-SFT adapters."
    )
    p.add_argument("--strategy", required=True, choices=["few_shot", "chain_of_thought"])
    p.add_argument("--benchmark", required=True, choices=["bird", "spider"])
    p.add_argument("--model", default=None,
                   help="Comma-separated model ids (default: both LLMs).")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=None)
    p.add_argument("--plan", default="experiments/experiment_plan.yaml")
    p.add_argument("--n_shots", type=int, default=3,
                   help="Number of in-context examples for few_shot (default 3).")
    p.add_argument("--output", default=None,
                   help="Output CSV path. Default: "
                        "results/tables/e2_{strategy}_{benchmark}_lora_llm.csv")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(ALL_MODELS)
    logger.info(
        f"E2 {args.strategy} on {args.benchmark} for LLM BIRD-SFT adapters: {model_ids}"
    )

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][args.benchmark]["eval_split"]

    few_shot_ex = None
    if args.strategy == "few_shot":
        few_shot_ex = _load_few_shot_examples(args.benchmark, n=args.n_shots)

    all_results = []
    for mcfg in models:
        base_id = mcfg["id"]
        if base_id not in LORA_SHORTNAME:
            logger.warning(
                f"Skipping {base_id}: not in the LLM eval set "
                f"({sorted(LORA_SHORTNAME)})."
            )
            continue
        lora_path = f"{ADAPTER_ROOT}/{ADAPTER_PREFIX}{LORA_SHORTNAME[base_id]}"
        if not Path(lora_path).exists():
            logger.error(f"Adapter directory not found: {lora_path} -- skipping {base_id}.")
            continue

        res = run_single(
            mcfg, args.benchmark, split, args.strategy, plan,
            limit=args.limit, offset=args.offset,
            lora_path=lora_path,
            few_shot_examples=few_shot_ex,
        )
        all_results.append(res)

    out_csv = args.output or f"results/tables/e2_{args.strategy}_{args.benchmark}_lora_llm.csv"
    _save_summary_csv(all_results, out_csv)
    logger.info(f"Done. Summary -> {out_csv}")


if __name__ == "__main__":
    main()
