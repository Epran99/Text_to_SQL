"""
Experiment runner for BIRD with trained LoRA adapter — Llama-3.1-8B-Instruct only.

Usage:
    python scripts/run_bird_lora_llama.py
    python scripts/run_bird_lora_llama.py --limit 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

MODEL_ID = "llama-3.1-8b"
LORA_PATH = "src/models/bird-lora-llama"
BENCHMARK = "bird"


def parse_args():
    parser = argparse.ArgumentParser(description="Run LoRA Llama-3.1-8B on BIRD")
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

    logger.info(f"Running LoRA inference — BIRD: {MODEL_ID}")

    models = resolve_models(plan, MODEL_ID)
    if not models:
        logger.error(f"Model {MODEL_ID} not found in experiment plan")
        return

    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    if not Path(LORA_PATH).exists():
        logger.error(f"LoRA path {LORA_PATH} not found!")
        return

    res = run_single(
        models[0], BENCHMARK, split, "lora_zero_shot", plan,
        limit=args.limit, offset=args.offset,
        lora_path=LORA_PATH,
    )

    _save_summary_csv([res], "results/tables/e1_bird_lora_llama.csv")
    logger.info("BIRD LoRA Llama experiment complete!")


if __name__ == "__main__":
    main()
