"""
E2 prompting-strategy eval for the 3 Stage 1 instruction-tuned base models.

The Group A instruct adapters (src/models/instruct-lora-{gptneo,phi15,pythia}/)
need a runner that loads base + adapter AND applies few-shot or chain-of-thought
prompting at inference time. None of the existing E2 scripts support adapters,
hence this dedicated runner.

Usage:
    python scripts/run_e2_instruct_lora.py --strategy few_shot --benchmark bird
    python scripts/run_e2_instruct_lora.py --strategy chain_of_thought --benchmark spider
    python scripts/run_e2_instruct_lora.py --strategy few_shot --benchmark bird --model phi-1.5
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

# The 3 Group A base models that went through Stage 1 instruction tuning.
ALL_MODELS = [
    "gpt-neo-1.3b",
    "phi-1.5",
    "pythia-2.8b",
]

# Map model id -> short directory name. Full adapter path:
# src/models/instruct-lora-{short}/
LORA_SHORTNAME = {
    "gpt-neo-1.3b": "gptneo",
    "phi-1.5":      "phi15",
    "pythia-2.8b":  "pythia",
}

ADAPTER_ROOT = "src/models"
ADAPTER_PREFIX = "instruct-lora-"


def parse_args():
    p = argparse.ArgumentParser(
        description="E2 prompting-strategy eval for Stage 1 instruction-tuned adapters."
    )
    p.add_argument("--strategy", required=True, choices=["few_shot", "chain_of_thought"])
    p.add_argument("--benchmark", required=True, choices=["bird", "spider"])
    p.add_argument("--model", default=None,
                   help="Comma-separated model ids (default: all 3).")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=None)
    p.add_argument("--plan", default="experiments/experiment_plan.yaml")
    p.add_argument("--n_shots", type=int, default=3,
                   help="Number of in-context examples for few_shot (default 3).")
    p.add_argument("--output", default=None,
                   help="Output CSV path. Default: "
                        "results/tables/e2_{strategy}_{benchmark}_instruct.csv")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(ALL_MODELS)
    logger.info(
        f"E2 {args.strategy} on {args.benchmark} for Stage 1 instruct adapters: {model_ids}"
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
                f"Skipping {base_id}: not in the Group A instruct set "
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

    out_csv = args.output or f"results/tables/e2_{args.strategy}_{args.benchmark}_instruct.csv"
    _save_summary_csv(all_results, out_csv)
    logger.info(f"Done. Summary -> {out_csv}")


if __name__ == "__main__":
    main()
