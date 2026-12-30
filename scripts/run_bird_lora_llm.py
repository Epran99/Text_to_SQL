"""
BIRD dev eval for the two LLM baselines (Llama-3.1-8B, Qwen2.5-Coder-7B)
with their BIRD-SFT LoRA adapters.

Dedicated runner -- separate from run_bird_lora.py (which handles only the 9
SLMs) so the LLM eval can be submitted independently and use heavier per-job
resources if needed.

Usage:
    python scripts/run_bird_lora_llm.py
    python scripts/run_bird_lora_llm.py --model llama-3.1-8b
    python scripts/run_bird_lora_llm.py --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

# The two LLM baselines for RQ5 (SLM-vs-LLM gap under identical pipeline).
ALL_MODELS = [
    "llama-3.1-8b",
    "qwen2.5-coder-7b",
]

# Map model id -> short directory name. Final adapter path:
# src/models/bird-lora-{short}/
LORA_SHORTNAME = {
    "llama-3.1-8b":     "llama",
    "qwen2.5-coder-7b": "qwencoder7",
}

BENCHMARK = "bird"
ADAPTER_ROOT = "src/models"
ADAPTER_PREFIX = "bird-lora-"
DEFAULT_OUTPUT = "results/tables/e1_bird_lora_llm.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="BIRD dev eval for the LLM baselines with BIRD-SFT LoRA adapters."
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Filter by model id(s), comma-separated. Default: both LLMs.",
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
    logger.info(f"BIRD eval (LLM BIRD-SFT adapters): {model_ids}")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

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
            logger.error(f"Adapter directory not found: {lora_path}  -- skipping {base_id}.")
            continue

        res = run_single(
            mcfg, BENCHMARK, split, "lora_zero_shot", plan,
            limit=args.limit, offset=args.offset,
            lora_path=lora_path,
        )
        all_results.append(res)

    _save_summary_csv(all_results, args.output)
    logger.info(f"BIRD LLM-LoRA eval complete! Summary: {args.output}")


if __name__ == "__main__":
    main()
