"""
Spider dev zero-shot eval for the 4 Stage 1 instruction-tuned base models.

Dedicated runner -- does NOT touch the BIRD-SFT cross-eval pipeline
(run_spider_with_bird_lora.py). Only loads the four `src/models/instruct-lora-{id}/`
adapters trained by scripts/run_instruction_tuning.py.

Usage:
    python scripts/run_spider_instruct_lora.py
    python scripts/run_spider_instruct_lora.py --model pythia-2.8b
    python scripts/run_spider_instruct_lora.py --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

# Group A only -- the three base models that went through Stage 1 instruction tuning.
# (OPT-1.3B was removed from the pipeline after its eval run failed with a
# device-side assert; the saved adapter remains on disk but is no longer wired in.)
ALL_MODELS = [
    "gpt-neo-1.3b",
    "phi-1.5",
    "pythia-2.8b",
]

# Maps experiment-plan model id -> short directory name. Final adapter path:
# src/models/instruct-lora-{short}/
LORA_SHORTNAME = {
    "gpt-neo-1.3b": "gptneo",
    "phi-1.5":      "phi15",
    "pythia-2.8b":  "pythia",
}

BENCHMARK = "spider"
ADAPTER_ROOT = "src/models"
ADAPTER_PREFIX = "instruct-lora-"
DEFAULT_OUTPUT = "results/tables/e1_spider_instruct_lora.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Zero-shot Spider eval for Stage 1 instruction-tuned base models."
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Filter by model id(s), comma-separated. Default: all 4 base models.",
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit examples per run (for testing).")
    parser.add_argument("--offset", type=int, default=None,
                        help="Skip first N examples (for dataset sharding).")
    parser.add_argument(
        "--plan", type=str, default="experiments/experiment_plan.yaml",
        help="Path to experiment plan YAML.",
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT}).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(ALL_MODELS)
    logger.info(f"Spider eval (Stage 1 instruct adapters): {model_ids}")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    all_results = []
    for mcfg in models:
        base_id = mcfg["id"]
        if base_id not in LORA_SHORTNAME:
            logger.warning(
                f"Skipping {base_id}: not in the Group A instruction-tuned set "
                f"({sorted(LORA_SHORTNAME)})."
            )
            continue
        lora_path = f"{ADAPTER_ROOT}/{ADAPTER_PREFIX}{LORA_SHORTNAME[base_id]}"
        if not Path(lora_path).exists():
            logger.error(f"Adapter directory not found: {lora_path}  -- skipping {base_id}.")
            continue

        res = run_single(
            mcfg, BENCHMARK, split, "lora_zero_shot", plan,
            limit=args.limit, offset=args.offset,
            lora_path=lora_path,
        )
        all_results.append(res)

    _save_summary_csv(all_results, args.output)
    logger.info(f"Spider instruct-LoRA eval complete! Summary: {args.output}")


if __name__ == "__main__":
    main()
