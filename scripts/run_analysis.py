"""
Post-hoc analysis scripts for experiments E3–E6.
Run after E1 and E2 inference is complete.

Usage:
    python scripts/run_analysis.py --experiment E3
    python scripts/run_analysis.py --experiment E4
    python scripts/run_analysis.py --all
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logger import setup_logger


# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #

def load_results(results_dir: str = "results/predictions") -> list[dict]:
    """Load all saved prediction JSON files."""
    rdir = Path(results_dir)
    all_results = []
    for f in sorted(rdir.glob("*.json")):
        with open(f, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            data["_file"] = f.name
            all_results.append(data)
    logger.info(f"Loaded {len(all_results)} result files from {rdir}")
    return all_results


def filter_results(results: list[dict], **kwargs) -> list[dict]:
    """Filter results by metadata fields (benchmark, prompt_strategy, etc.)."""
    filtered = results
    for key, value in kwargs.items():
        if value is not None:
            filtered = [r for r in filtered if r.get(key) == value]
    return filtered


def save_csv(rows: list[dict], path: str):
    """Save list of dicts to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Saved {len(rows)} rows to {out}")


# ------------------------------------------------------------------ #
#  SQL Feature Detection
# ------------------------------------------------------------------ #

def detect_sql_features(sql: str) -> list[str]:
    """Detect which SQL features are used in a gold query."""
    sql_upper = sql.upper()
    features = []

    if " JOIN " in sql_upper:
        features.append("join")
    elif not features:
        features.append("single_table")

    if sql_upper.count("SELECT") > 1:
        features.append("subquery")

    agg_pattern = r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\("
    if re.search(agg_pattern, sql_upper):
        features.append("aggregation")

    if "GROUP BY" in sql_upper:
        features.append("group_by")

    if "HAVING" in sql_upper:
        features.append("having")

    if "ORDER BY" in sql_upper and "LIMIT" in sql_upper:
        features.append("order_by_limit")

    set_ops = ["UNION", "INTERSECT", "EXCEPT"]
    if any(op in sql_upper for op in set_ops):
        features.append("set_operations")

    if not features:
        features.append("single_table")

    return features


# ------------------------------------------------------------------ #
#  E3 — SQL Complexity Analysis
# ------------------------------------------------------------------ #

def run_e3(results: list[dict]):
    """E3: Break down Spider results by difficulty and SQL features."""
    logger.info("=== E3: SQL Complexity Analysis ===")

    spider_results = filter_results(results, benchmark="spider", prompt_strategy="zero_shot")
    if not spider_results:
        logger.error("No Spider zero-shot results found. Run E1 first.")
        return

    # --- By Difficulty ---
    difficulty_rows = []
    for r in spider_results:
        preds = r.get("predictions", [])
        diff_groups = defaultdict(list)
        for p in preds:
            diff = p.get("difficulty", "unknown")
            diff_groups[diff].append(p)

        for diff, group in sorted(diff_groups.items()):
            correct = sum(
                1 for p in group
                if p["predicted_sql"].strip().lower().rstrip(";")
                == p["gold_sql"].strip().lower().rstrip(";")
            )
            difficulty_rows.append({
                "model_id": r["model_id"],
                "model_size_b": r["model_size_b"],
                "difficulty": diff,
                "num_examples": len(group),
                "exact_match": round(correct / len(group), 4) if group else 0,
            })

    save_csv(difficulty_rows, "results/tables/e3_difficulty_breakdown.csv")

    # --- By SQL Feature ---
    feature_rows = []
    for r in spider_results:
        preds = r.get("predictions", [])
        feature_groups = defaultdict(list)
        for p in preds:
            features = detect_sql_features(p.get("gold_sql", ""))
            for feat in features:
                feature_groups[feat].append(p)

        for feat, group in sorted(feature_groups.items()):
            correct = sum(
                1 for p in group
                if p["predicted_sql"].strip().lower().rstrip(";")
                == p["gold_sql"].strip().lower().rstrip(";")
            )
            feature_rows.append({
                "model_id": r["model_id"],
                "model_size_b": r["model_size_b"],
                "sql_feature": feat,
                "num_examples": len(group),
                "exact_match": round(correct / len(group), 4) if group else 0,
            })

    save_csv(feature_rows, "results/tables/e3_feature_breakdown.csv")
    logger.info("E3 complete.")


# ------------------------------------------------------------------ #
#  E4 — Scaling Analysis
# ------------------------------------------------------------------ #

def run_e4(results: list[dict]):
    """E4: Model size vs. accuracy scaling curves."""
    logger.info("=== E4: Scaling Analysis ===")

    zs_results = filter_results(results, prompt_strategy="zero_shot")
    if not zs_results:
        logger.error("No zero-shot results found. Run E1 first.")
        return

    rows = []
    for r in zs_results:
        m = r.get("metrics", {})
        rows.append({
            "model_id": r["model_id"],
            "model_size_b": r["model_size_b"],
            "model_type": r["model_type"],
            "benchmark": r["benchmark"],
            "execution_accuracy": m.get("execution_accuracy", 0),
            "exact_match": m.get("exact_match", 0),
            "valid_sql_rate": m.get("valid_sql_rate", 0),
            "avg_generation_time": m.get("avg_generation_time", 0),
        })

    save_csv(rows, "results/tables/e4_scaling_data.csv")
    logger.info("E4 complete. Use notebooks to generate plots.")


# ------------------------------------------------------------------ #
#  E5 — Base vs. Instruction-Tuned
# ------------------------------------------------------------------ #

def run_e5(results: list[dict]):
    """E5: Compare base vs. instruction-tuned model groups."""
    logger.info("=== E5: Base vs. Instruction-Tuned ===")

    rows = []
    for r in results:
        m = r.get("metrics", {})
        rows.append({
            "model_id": r["model_id"],
            "model_size_b": r["model_size_b"],
            "model_type": r["model_type"],
            "benchmark": r["benchmark"],
            "prompt_strategy": r["prompt_strategy"],
            "execution_accuracy": m.get("execution_accuracy", 0),
            "exact_match": m.get("exact_match", 0),
            "valid_sql_rate": m.get("valid_sql_rate", 0),
        })

    save_csv(rows, "results/tables/e5_base_vs_instruct.csv")

    # Summary stats
    base_accs = [r["execution_accuracy"] for r in rows if r["model_type"] == "base"]
    inst_accs = [r["execution_accuracy"] for r in rows if r["model_type"] == "instruct"]

    if base_accs and inst_accs:
        print("\n" + "=" * 50)
        print("  Base vs. Instruction-Tuned Summary")
        print("=" * 50)
        print(f"  Base models     — Mean EX: {sum(base_accs)/len(base_accs):.4f} (n={len(base_accs)})")
        print(f"  Instruct models — Mean EX: {sum(inst_accs)/len(inst_accs):.4f} (n={len(inst_accs)})")
        print("=" * 50)

    logger.info("E5 complete.")


# ------------------------------------------------------------------ #
#  E6 — Error Analysis (automated part)
# ------------------------------------------------------------------ #

def classify_error(predicted: str, gold: str) -> str:
    """Attempt automatic classification of a prediction error."""
    pred = predicted.strip().upper()
    gold_up = gold.strip().upper()

    # Check if valid SQL
    if not pred or pred in ("", "NULL", "NONE"):
        return "incomplete_query"

    # Basic syntax check
    if not pred.startswith("SELECT") and "SELECT" not in pred:
        return "extra_content"

    # Check for truncation
    paren_balance = pred.count("(") - pred.count(")")
    if paren_balance != 0:
        return "incomplete_query"

    # Check table mismatches
    gold_tables = set(re.findall(r'\bFROM\s+(\w+)', gold_up))
    gold_tables.update(re.findall(r'\bJOIN\s+(\w+)', gold_up))
    pred_tables = set(re.findall(r'\bFROM\s+(\w+)', pred))
    pred_tables.update(re.findall(r'\bJOIN\s+(\w+)', pred))

    if gold_tables and pred_tables and not gold_tables.intersection(pred_tables):
        return "wrong_table"

    # Check column mismatches (simplified)
    gold_cols = set(re.findall(r'SELECT\s+(.+?)\s+FROM', gold_up))
    pred_cols = set(re.findall(r'SELECT\s+(.+?)\s+FROM', pred))
    if gold_cols != pred_cols and gold_tables == pred_tables:
        return "wrong_column"

    # Check aggregation
    gold_aggs = set(re.findall(r'\b(COUNT|SUM|AVG|MIN|MAX)\b', gold_up))
    pred_aggs = set(re.findall(r'\b(COUNT|SUM|AVG|MIN|MAX)\b', pred))
    if gold_aggs != pred_aggs:
        return "wrong_aggregation"

    # Check missing conditions
    if "WHERE" in gold_up and "WHERE" not in pred:
        return "missing_condition"

    # Check JOIN
    if "JOIN" in gold_up and "JOIN" not in pred:
        return "wrong_join"

    return "correct_different_form"


def run_e6(results: list[dict], sample_size: int = 100):
    """E6: Automated error classification."""
    logger.info("=== E6: Error Analysis ===")

    all_errors = []

    for r in results:
        preds = r.get("predictions", [])
        errors = [
            p for p in preds
            if p["predicted_sql"].strip().lower().rstrip(";")
            != p["gold_sql"].strip().lower().rstrip(";")
        ]

        for err in errors[:sample_size // max(len(results), 1)]:
            category = classify_error(err["predicted_sql"], err["gold_sql"])
            all_errors.append({
                "model_id": r["model_id"],
                "model_size_b": r["model_size_b"],
                "benchmark": r["benchmark"],
                "question": err["question"][:100],
                "gold_sql": err["gold_sql"][:150],
                "predicted_sql": err["predicted_sql"][:150],
                "error_category": category,
            })

    save_csv(all_errors, "results/tables/e6_error_samples.csv")

    # Distribution summary
    dist_rows = []
    model_cats = defaultdict(lambda: defaultdict(int))
    for e in all_errors:
        model_cats[e["model_id"]][e["error_category"]] += 1

    for model_id, cats in model_cats.items():
        total = sum(cats.values())
        row = {"model_id": model_id, "total_errors": total}
        for cat, count in sorted(cats.items()):
            row[cat] = count
            row[f"{cat}_pct"] = round(count / total * 100, 1) if total else 0
        dist_rows.append(row)

    if dist_rows:
        # Normalize columns
        all_cats = set()
        for row in dist_rows:
            all_cats.update(k for k in row if not k.startswith("model") and not k.startswith("total"))
        save_csv(dist_rows, "results/tables/e6_error_distribution.csv")

    logger.info(f"E6 complete. Classified {len(all_errors)} errors.")


# ------------------------------------------------------------------ #
#  CLI
# ------------------------------------------------------------------ #

def parse_args():
    parser = argparse.ArgumentParser(description="Run post-hoc analyses (E3–E6)")
    parser.add_argument(
        "--experiment", type=str, default="all",
        choices=["E3", "E4", "E5", "E6", "all"],
        help="Which analysis to run",
    )
    parser.add_argument(
        "--results_dir", type=str, default="results/predictions",
        help="Directory with prediction JSON files",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()

    results = load_results(args.results_dir)
    if not results:
        logger.error("No results found. Run E1/E2 experiments first.")
        return

    if args.experiment in ("E3", "all"):
        run_e3(results)

    if args.experiment in ("E4", "all"):
        run_e4(results)

    if args.experiment in ("E5", "all"):
        run_e5(results)

    if args.experiment in ("E6", "all"):
        run_e6(results)


if __name__ == "__main__":
    main()
