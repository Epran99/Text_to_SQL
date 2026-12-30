"""
Experiment runner for BIRD with trained LoRA adapters.

By default, uses the BIRD-SFT adapters at src/models/bird-lora-{short}. Pass
--adapter_prefix instruct-lora- to instead evaluate the Stage 1 instruction-
tuned adapters (Group A base models only) without any BIRD-specific SFT yet.

Usage:
    # Default: BIRD-SFT adapters
    python scripts/run_bird_lora.py
    python scripts/run_bird_lora.py --limit 50
    python scripts/run_bird_lora.py --model tinyllama-1.1b

    # Eval Stage 1 instruction-tuned base models on BIRD zero-shot:
    python scripts/run_bird_lora.py --model gpt-neo-1.3b \\
        --adapter_prefix instruct-lora- \\
        --output results/tables/e1_bird_instruct_gptneo.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

ALL_MODELS = [
    "tinyllama-1.1b",
    "gpt-neo-1.3b",
    "phi-1.5",
    "gemma-2b",
    "pythia-2.8b",
    "phi-3-3.8b",
    "qwen2.5-1.5b",
    "qwen2.5-3b",
    "smollm2-1.7b",
]
BENCHMARK = "bird"

# Map model id -> short directory name used inside src/models/. Full adapter
# path is src/models/{adapter_prefix}{short}{suffix}, e.g.:
#   src/models/bird-lora-opt           (default)
#   src/models/bird-lora-opt-v2        (--suffix=-v2)
#   src/models/instruct-lora-opt       (--adapter_prefix=instruct-lora-)
LORA_SHORTNAME = {
    "tinyllama-1.1b": "tinyllama",
    "gpt-neo-1.3b":   "gptneo",
    "phi-1.5":        "phi15",
    "gemma-2b":       "gemma",
    "pythia-2.8b":    "pythia",
    "phi-3-3.8b":     "phi3",
    "qwen2.5-1.5b":   "qwen15",
    "qwen2.5-3b":     "qwen3",
    "smollm2-1.7b":   "smollm2",
}

def parse_args():
    parser = argparse.ArgumentParser(description="Run LoRA 6 models on BIRD")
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
    parser.add_argument(
        "--suffix", type=str, default="",
        help="Adapter directory suffix, e.g. '-v2' to use {prefix}{short}-v2.",
    )
    parser.add_argument(
        "--adapter_prefix", type=str, default="bird-lora-",
        help="Prefix for adapter directory under src/models/. "
             "Default 'bird-lora-' uses the BIRD-SFT adapters. "
             "Use 'instruct-lora-' to evaluate the Stage 1 instruction-tuned "
             "adapters (Group A base models only).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output CSV path. Default uses adapter_prefix in the filename so "
             "BIRD-SFT and instruct-only runs don't overwrite each other.",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(ALL_MODELS)
    logger.info(f"Running LoRA inference — BIRD: {model_ids} "
                f"(adapter_prefix={args.adapter_prefix}, suffix={args.suffix!r})")

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][BENCHMARK]["eval_split"]

    all_results = []
    for mcfg in models:
        base_id = mcfg["id"]
        if base_id not in LORA_SHORTNAME:
            logger.warning(f"Skipping {base_id}: no known LoRA short name mapping.")
            continue
        lora_path = f"src/models/{args.adapter_prefix}{LORA_SHORTNAME[base_id]}{args.suffix}"
        if not Path(lora_path).exists():
            logger.error(f"LoRA path {lora_path} for {base_id} not found!")
            continue

        res = run_single(
            mcfg, BENCHMARK, split, "lora_zero_shot", plan,
            limit=args.limit, offset=args.offset,
            lora_path=lora_path
        )
        all_results.append(res)

    # Default output reflects the adapter_prefix so concurrent runs don't clobber.
    if args.output:
        out_path = args.output
    else:
        # Strip trailing '-' for filename cleanliness: bird-lora- -> bird_lora
        tag = args.adapter_prefix.rstrip("-").replace("-", "_")
        out_path = f"results/tables/e1_bird_{tag}{args.suffix}.csv"
    _save_summary_csv(all_results, out_path)
    logger.info(f"BIRD LoRA experiment complete! Summary: {out_path}")

if __name__ == "__main__":
    main()
