"""
Experiment runner — executes experiments defined in experiment_plan.yaml.

Usage:
    python scripts/run_experiment.py --experiment E1
    python scripts/run_experiment.py --experiment E2 --model phi-3-3.8b
    python scripts/run_experiment.py --experiment E1 --benchmark spider --limit 50
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import BenchmarkLoader
from src.data.preprocessor import DataPreprocessor
from src.evaluation.metrics import compute_metrics, is_valid_sql
from src.models.slm_wrapper import SLMWrapper
from src.prompts.templates import PromptBuilder
from src.utils.logger import setup_logger


def _is_gated_repo_error(exc: Exception) -> bool:
    """Return True if an exception indicates gated/restricted HF model access."""
    msg = str(exc).lower()
    gated_markers = [
        "gated repo",
        "cannot access gated repo",
        "you are trying to access a gated repo",
        "403 client error",
        "restricted and you are not in the authorized list",
    ]
    return any(marker in msg for marker in gated_markers)


# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #

def load_plan(plan_path: str = "experiments/experiment_plan.yaml") -> dict:
    with open(plan_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_all_models(plan: dict) -> list[dict]:
    """Flatten base + instruct model lists."""
    models = []
    for group in ["base_models", "instruct_models"]:
        models.extend(plan["models"].get(group, []))
    return models


def resolve_models(plan: dict, model_filter: str | None) -> list[dict]:
    """Return list of model configs, optionally filtered by id."""
    all_models = get_all_models(plan)
    if model_filter and model_filter != "all":
        ids = [m.strip() for m in model_filter.split(",")]
        return [m for m in all_models if m["id"] in ids]
    return all_models


def run_single(
    model_cfg: dict,
    benchmark: str,
    split: str,
    prompt_strategy: str,
    plan: dict,
    limit: int | None = None,
    offset: int | None = None,
    few_shot_examples: list | None = None,
    lora_path: str | None = None,
    max_new_tokens: int | None = None,
) -> dict:
    """Run inference + evaluation for one (model, benchmark, strategy) combo.

    max_new_tokens, if given, overrides both the per-model config default and
    the hardcoded 512 -- needed for SynSQL-style models that emit a long
    <think> block before the <answer> SQL.
    """

    run_id = f"{model_cfg['id']}_{benchmark}_{prompt_strategy}"
    if lora_path:
        run_id += "_lora"
    if offset is not None:
        run_id += f"_shard{offset}"
    logger.info(f"=== RUN: {run_id} ===")

    # 1. Load data
    bench_cfg = plan["benchmarks"][benchmark]
    loader = BenchmarkLoader(bench_cfg["path"].rsplit("/", 1)[0])
    # Reconstruct data dir properly
    data_dir = "data/raw"
    loader = BenchmarkLoader(data_dir)
    examples = loader.load(benchmark, split)

    if offset:
        examples = examples[offset:]
    if limit:
        examples = examples[:limit]

    if not examples:
        logger.error(f"No examples loaded for {benchmark}/{split}")
        return {"run_id": run_id, "error": "no data"}

    logger.info(f"Loaded {len(examples)} examples")

    # 2. Load model. Resolution order for max_new_tokens:
    #   1. explicit arg (e.g. SynSQL eval needs ~768 for <think>+<answer>)
    #   2. per-model config (e.g. Pythia's 256 for the BIRD few-shot OOM fix)
    #   3. hardcoded 512 default
    model_max_new_tokens = (
        max_new_tokens
        if max_new_tokens is not None
        else int(model_cfg.get("inference_max_new_tokens", 512))
    )
    model = SLMWrapper(
        model_name=model_cfg["name"],
        quantization=model_cfg.get("quantization"),
        max_new_tokens=model_max_new_tokens,
        lora_path=lora_path,
    )
    try:
        model.load()
    except Exception as exc:
        if _is_gated_repo_error(exc):
            logger.error(
                f"Skipping {model_cfg['id']} due to gated model access: {model_cfg['name']}"
            )
            logger.error(
                "To run this model, request access on Hugging Face and set "
                "HUGGINGFACE_HUB_TOKEN (or HF_TOKEN) in your job environment."
            )
            return {
                "run_id": run_id,
                "model_id": model_cfg["id"],
                "benchmark": benchmark,
                "prompt_strategy": prompt_strategy,
                "error": "gated_repo_access_denied",
                "error_detail": str(exc),
            }
        raise

    # 3. Run inference
    preprocessor = DataPreprocessor()
    prompt_builder = PromptBuilder()
    db_base_path = f"data/raw/{benchmark}/database"

    predictions = []
    total_time = 0.0

    from tqdm import tqdm
    import time

    # Resolution order for batch_size:
    #   1. Per-model override in experiment_plan.yaml (e.g. pythia-2.8b sets it
    #      to 1 because batch_size 8 OOMs at 2048 context with the LoRA adapter).
    #   2. INFERENCE_BATCH_SIZE env var (for ad-hoc tuning per job).
    #   3. Default 8.
    if "inference_batch_size" in model_cfg:
        batch_size = int(model_cfg["inference_batch_size"])
        logger.info(f"Using per-model inference_batch_size={batch_size} from experiment_plan.yaml")
    else:
        batch_size = int(os.environ.get("INFERENCE_BATCH_SIZE", "8"))
    for i in tqdm(range(0, len(examples), batch_size), desc=f"{model_cfg['id']} / {benchmark}"):
        batch_examples = examples[i:i+batch_size]
        prompts = []
        
        for example in batch_examples:
            processed = preprocessor.prepare_example(example, db_base_path)
            prompt = prompt_builder.build_prompt(
                strategy=prompt_strategy,
                question=processed["normalized_question"],
                schema=processed["schema"],
                examples=few_shot_examples,
                db_id=example.get("db_id", example.get("table_id", "")),
            )
            prompts.append(prompt)

        t0 = time.time()
        # Generate batch
        predicted_sqls = model.generate_batch(prompts, batch_size=batch_size)
        gen_time = time.time() - t0
        total_time += gen_time

        avg_gen_time = gen_time / len(batch_examples)

        for example, predicted_sql in zip(batch_examples, predicted_sqls):
            predictions.append({
                "question": example["question"],
                "gold_sql": example["query"],
                "predicted_sql": predicted_sql,
                "db_id": example.get("db_id", example.get("table_id", "")),
                "difficulty": example.get("difficulty", "unknown"),
                "generation_time_s": round(avg_gen_time, 3),
            })

    # 4. Compute metrics
    metrics = compute_metrics(
        predictions,
        db_base_path,
        skip_execution_accuracy=(benchmark == "wikisql"),
    )
    metrics["avg_generation_time"] = round(total_time / len(predictions), 3)
    metrics["total_time_s"] = round(total_time, 1)

    # 5. Get model info
    model_info = model.get_model_info()

    # 6. Assemble result
    result = {
        "run_id": run_id,
        "model_id": model_cfg["id"],
        "model_name": model_cfg["name"],
        "model_size_b": model_cfg["size_b"],
        "model_type": model_cfg["type"],
        "benchmark": benchmark,
        "split": split,
        "prompt_strategy": prompt_strategy,
        "num_examples": len(predictions),
        "metrics": metrics,
        "model_info": model_info,
        "timestamp": datetime.now().isoformat(),
        "predictions": predictions,
    }

    # 7. Save
    out_dir = Path("results/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info(
        f"  EX={metrics['execution_accuracy']:.4f}  "
        f"VES={metrics.get('valid_efficiency_score', 0.0):.4f}  "
        f"EM={metrics['exact_match']:.4f}  "
        f"VR={metrics['valid_sql_rate']:.4f}  "
        f"avg_t={metrics['avg_generation_time']:.2f}s"
    )
    logger.info(f"  Saved to {out_path}")

    # Free GPU memory
    del model
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    return result


# ------------------------------------------------------------------ #
#  Experiment Executors
# ------------------------------------------------------------------ #

def run_e1(plan: dict, model_filter: str | None, benchmark_filter: str | None, limit: int | None, offset: int | None = None):
    """E1: Main benchmark comparison (all models × all benchmarks × zero-shot)."""
    models = resolve_models(plan, model_filter)
    benchmarks = ["spider", "bird", "wikisql"]
    if benchmark_filter:
        benchmarks = [b.strip() for b in benchmark_filter.split(",")]

    all_results = []
    for bench in benchmarks:
        split = plan["benchmarks"][bench]["eval_split"]
        for mcfg in models:
            res = run_single(mcfg, bench, split, "zero_shot", plan, limit=limit, offset=offset)
            all_results.append(res)

    # Save summary table
    _save_summary_csv(all_results, "results/tables/e1_main_comparison.csv")
    return all_results


def run_e2(plan: dict, model_filter: str | None, limit: int | None):
    """E2: Prompting strategy ablation (all models × 3 strategies × Spider)."""
    models = resolve_models(plan, model_filter)
    strategies = ["zero_shot", "few_shot", "chain_of_thought"]

    all_results = []
    for strategy in strategies:
        few_shot_ex = None
        if strategy == "few_shot":
            few_shot_ex = _load_few_shot_examples("spider", n=3)

        for mcfg in models:
            # Reuse E1 zero-shot Spider results when available to avoid
            # re-running the same (model, spider, zero_shot) inference.
            if strategy == "zero_shot":
                existing = _find_existing_result(mcfg["id"], "spider", "zero_shot")
                if existing:
                    logger.info(
                        f"Reusing E1 result for {mcfg['id']} / spider / zero_shot: "
                        f"{existing['_file']}"
                    )
                    all_results.append(existing)
                    continue

            res = run_single(
                mcfg, "spider", "dev", strategy, plan,
                limit=limit, few_shot_examples=few_shot_ex,
            )
            all_results.append(res)

    _save_summary_csv(all_results, "results/tables/e2_prompting_ablation.csv")
    return all_results


def _load_few_shot_examples(benchmark: str, n: int = 3) -> list[dict]:
    """Load n examples from the training set for few-shot prompting, with real schemas."""
    # BIRD ships train data under train/train.json with a separate train_databases dir.
    # Spider ships train.json + database/ directly under data/raw/spider/.
    candidates = [
        (Path(f"data/raw/{benchmark}/train.json"), f"data/raw/{benchmark}/database"),
        (Path(f"data/raw/{benchmark}/train/train.json"), f"data/raw/{benchmark}/train/train_databases"),
    ]
    train_path = None
    db_base_path = None
    for tp, db in candidates:
        if tp.exists():
            train_path = tp
            db_base_path = db
            break
    if train_path is None:
        logger.warning(f"No training data for few-shot: tried {[str(c[0]) for c in candidates]}")
        return []

    with open(train_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    preprocessor = DataPreprocessor()

    # Pick first n examples (could be randomized with seed)
    examples = []
    for item in data[:n]:
        raw = {
            "question": item.get("question", ""),
            "query": item.get("query", item.get("SQL", "")),
            "db_id": item.get("db_id", ""),
        }
        processed = preprocessor.prepare_example(raw, db_base_path)
        examples.append({
            "question": raw["question"],
            "query": raw["query"],
            "schema": processed.get("schema", ""),
        })
    return examples


def _save_summary_csv(results: list[dict], path: str):
    def _find_existing_result(model_id: str, benchmark: str, strategy: str) -> dict | None:
        """Return the most recent saved result for a (model, benchmark, strategy) combo."""
        pred_dir = Path("results/predictions")
        if not pred_dir.exists():
            return None
        pattern = f"{model_id}_{benchmark}_{strategy}_*.json"
        matches = sorted(pred_dir.glob(pattern), reverse=True)  # newest first
        if not matches:
            return None
        with open(matches[0], "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_file"] = matches[0].name
        return data


def _save_summary_csv(results: list[dict], path: str):
    """Save a summary CSV from a list of experiment results."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        if "error" in r:
            continue
        m = r.get("metrics", {})
        rows.append({
            "model_id": r["model_id"],
            "model_size_b": r["model_size_b"],
            "model_type": r["model_type"],
            "benchmark": r["benchmark"],
            "prompt_strategy": r["prompt_strategy"],
            "num_examples": r["num_examples"],
            "execution_accuracy": m.get("execution_accuracy"),  # None for WikiSQL
            "valid_efficiency_score": m.get("valid_efficiency_score"),
            "exact_match": m.get("exact_match", 0),
            "valid_sql_rate": m.get("valid_sql_rate", 0),
            "avg_generation_time": m.get("avg_generation_time", 0),
        })

    if rows:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Summary saved to {out_path}")


# ------------------------------------------------------------------ #
#  CLI
# ------------------------------------------------------------------ #

def parse_args():
    parser = argparse.ArgumentParser(description="Run thesis experiments")
    parser.add_argument(
        "--experiment", type=str, required=True,
        choices=["E1", "E2", "E1E2", "all"],
        help="Which experiment to run",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Filter by model id(s), comma-separated (default: all)",
    )
    parser.add_argument(
        "--benchmark", type=str, default=None,
        help="Filter by benchmark(s), comma-separated (E1 only)",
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
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()
    plan = load_plan(args.plan)

    logger.info(f"Running experiment: {args.experiment}")

    if args.experiment in ("E1", "all", "E1E2"):
        run_e1(plan, args.model, args.benchmark, args.limit, args.offset)

    if args.experiment in ("E2", "all", "E1E2"):
        run_e2(plan, args.model, args.limit)

    logger.info("Experiment(s) complete!")


if __name__ == "__main__":
    main()
