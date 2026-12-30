"""
Eval for SynSQL-SFT adapters using the MATCHING SynSQL prompt format.

CRITICAL: SynSQL-trained models were SFT'd on the SynSQL-Think-916k format
(Task Overview ... ### Response: <think>...</think><answer>SQL</answer>). They
must be evaluated with the same prompt (strategy="synsql_zero_shot") and the
<answer>-tag extraction in slm_wrapper._postprocess_sql, or scores collapse to
near-zero (the model emits <answer> tags the old extractor can't parse).

Covers both:
  - Group B (synsql-lora-{id})            -> --suffix "" (default)
  - Group A (synsql-lora-{id}-from-instruct) -> --suffix -from-instruct

Usage:
    # Group B on BIRD:
    python scripts/run_synsql_eval.py --benchmark bird \\
        --model tinyllama-1.1b,gemma-2b
    # Group A (from-instruct) on Spider:
    python scripts/run_synsql_eval.py --benchmark spider --suffix -from-instruct \\
        --model gpt-neo-1.3b,phi-1.5,pythia-2.8b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, run_single, _save_summary_csv
from src.utils.logger import setup_logger

# All models that have a SynSQL-SFT track. Group B trains from raw instruct base;
# Group A trains from the Stage 1 instruct adapter (use --suffix -from-instruct).
LORA_SHORTNAME = {
    # Group B
    "tinyllama-1.1b": "tinyllama",
    "qwen2.5-1.5b":   "qwen15",
    "smollm2-1.7b":   "smollm2",
    "gemma-2b":       "gemma",
    "qwen2.5-3b":     "qwen3",
    "phi-3-3.8b":     "phi3",
    # Group A (only valid with --suffix -from-instruct)
    "gpt-neo-1.3b":   "gptneo",
    "phi-1.5":        "phi15",
    "pythia-2.8b":    "pythia",
}

STRATEGY = "synsql_zero_shot"
ADAPTER_ROOT = "src/models"


def parse_args():
    p = argparse.ArgumentParser(description="Eval SynSQL-SFT adapters with matching prompt format.")
    p.add_argument("--benchmark", required=True, choices=["bird", "spider"])
    p.add_argument("--model", default=None,
                   help="Comma-separated model ids. Default: all 9 SynSQL models "
                        "(but adapters missing on disk are skipped).")
    p.add_argument("--adapter_prefix", default="synsql-lora-")
    p.add_argument("--suffix", default="",
                   help="Adapter dir suffix. '' for Group B, '-from-instruct' for Group A.")
    p.add_argument("--max_new_tokens", type=int, default=768,
                   help="Budget for <think>+<answer>. Use 512 for the 2048-ctx "
                        "Group A models so the prompt has room.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=None)
    p.add_argument("--plan", default="experiments/experiment_plan.yaml")
    p.add_argument("--output", default=None,
                   help="Output CSV. Default: results/tables/e1_{benchmark}_synsql{suffix}.csv")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(LORA_SHORTNAME)
    logger.info(
        f"SynSQL eval on {args.benchmark} (prefix={args.adapter_prefix}, "
        f"suffix={args.suffix!r}, max_new_tokens={args.max_new_tokens}): {model_ids}"
    )

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][args.benchmark]["eval_split"]

    all_results = []
    for mcfg in models:
        base_id = mcfg["id"]
        if base_id not in LORA_SHORTNAME:
            logger.warning(f"Skipping {base_id}: no SynSQL adapter mapping.")
            continue
        lora_path = f"{ADAPTER_ROOT}/{args.adapter_prefix}{LORA_SHORTNAME[base_id]}{args.suffix}"
        adapter_cfg = Path(lora_path) / "adapter_config.json"
        if not adapter_cfg.exists():
            # Dir may exist with checkpoint-XXX subdirs if training is still in
            # flight; adapter_config.json only lands when training completes.
            logger.error(
                f"adapter_config.json not found at {adapter_cfg} -- skipping "
                f"{base_id} (training not finished yet, or partial save)."
            )
            continue

        res = run_single(
            mcfg, args.benchmark, split, STRATEGY, plan,
            limit=args.limit, offset=args.offset,
            lora_path=lora_path,
            max_new_tokens=args.max_new_tokens,
        )
        all_results.append(res)

    if args.output:
        out_path = args.output
    else:
        out_path = f"results/tables/e1_{args.benchmark}_synsql{args.suffix}.csv"
    _save_summary_csv(all_results, out_path)
    logger.info(f"SynSQL eval complete! Summary: {out_path}")


if __name__ == "__main__":
    main()
