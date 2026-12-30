"""
Aggregate baseline execution accuracies across all models, benchmarks,
and prompt strategies into a single comparison table.

Sources:
  1. results/predictions/*.json  (Spider zero-shot / few-shot full evals,
                                  BIRD smoke tests)
  2. Hard-coded BIRD LoRA dev results from cluster eval logs
     (eval_lora_bird_808348.err, eval_lora_bird_llama log).

Outputs:
  - results/tables/baseline_comparison.csv
  - results/tables/baseline_comparison.md     (pretty markdown table)
  - results/figures/baseline_ex_by_model.png  (bar chart, if matplotlib)

Filters out runs with num_examples < MIN_N to avoid noisy smoke tests.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

# Minimum examples for a run to count toward the comparison.
MIN_N = 100

# Real BIRD LoRA dev results (n=1534) extracted from cluster err logs.
BIRD_LORA_RESULTS = [
    # model_id,            size, type,     EX,     EM,     VR,     avg_t
    ("gpt-neo-1.3b",       1.3, "base",    0.0000, 0.0000, 0.9993, 5.05),
    ("phi-1.5",            1.5, "base",    0.0020, 0.0007, 0.9993, 3.42),
    ("pythia-2.8b",        2.8, "base",    0.0059, 0.0000, 1.0000, 4.07),
    ("tinyllama-1.1b",     1.1, "instruct",0.0130, 0.0026, 1.0000, 2.70),
    ("gemma-2b",           2.0, "instruct",0.0319, 0.0072, 1.0000, 1.41),
    ("phi-3-3.8b",         3.8, "instruct",0.1428, 0.0489, 1.0000, 1.67),
    ("llama-3.1-8b",       8.0, "instruct",0.1845, 0.0593, 1.0000, 1.57),
]

MODEL_META = {
    "tinyllama-1.1b": (1.1, "instruct"),
    "gpt-neo-1.3b":   (1.3, "base"),
    "phi-1.5":        (1.5, "base"),
    "gemma-2b":       (2.0, "instruct"),
    "pythia-2.8b":    (2.8, "base"),
    "phi-3-3.8b":     (3.8, "instruct"),
    "llama-3.1-8b":   (8.0, "instruct"),
}


def load_predictions(results_dir: str) -> list[dict]:
    rows = []
    for fp in sorted(glob.glob(f"{results_dir}/*.json")):
        try:
            d = json.load(open(fp))
        except (json.JSONDecodeError, OSError):
            continue
        n = d.get("num_examples", 0)
        if n < MIN_N:
            continue
        m = d.get("metrics", {}) or {}
        model_id = d.get("model_id", "?")
        size, mtype = MODEL_META.get(model_id, (None, "?"))
        rows.append({
            "model_id": model_id,
            "model_size_b": d.get("model_size_b", size),
            "model_type": d.get("model_type", mtype),
            "benchmark": d.get("benchmark", "?"),
            "prompt_strategy": d.get("prompt_strategy", "?"),
            "num_examples": n,
            "execution_accuracy": m.get("execution_accuracy", 0.0),
            "exact_match": m.get("exact_match", 0.0),
            "valid_sql_rate": m.get("valid_sql_rate", 0.0),
            "avg_generation_time": m.get("avg_generation_time", 0.0),
            "source": Path(fp).name,
        })
    return rows


def add_bird_lora_rows() -> list[dict]:
    rows = []
    for model_id, size, mtype, ex, em, vr, t in BIRD_LORA_RESULTS:
        rows.append({
            "model_id": model_id,
            "model_size_b": size,
            "model_type": mtype,
            "benchmark": "bird",
            "prompt_strategy": "lora_zero_shot",
            "num_examples": 1534,
            "execution_accuracy": ex,
            "exact_match": em,
            "valid_sql_rate": vr,
            "avg_generation_time": t,
            "source": "cluster_err_log",
        })
    return rows


def write_csv(rows: list[dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["model_id", "model_size_b", "model_type", "benchmark",
              "prompt_strategy", "num_examples", "execution_accuracy",
              "exact_match", "valid_sql_rate", "avg_generation_time", "source"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"Wrote {path} ({len(rows)} rows)")


def write_markdown(rows: list[dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Group by benchmark, then sort by strategy then EX desc.
    by_bench: dict[str, list[dict]] = {}
    for r in rows:
        by_bench.setdefault(r["benchmark"], []).append(r)

    lines = ["# Baseline Execution Accuracy Comparison", ""]
    lines.append(f"Filter: only runs with `num_examples >= {MIN_N}`.")
    lines.append("")
    for bench in sorted(by_bench):
        lines.append(f"## {bench.upper()}")
        lines.append("")
        lines.append("| Model | Size (B) | Type | Strategy | n | EX | EM | VR | avg t (s) |")
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
        sub = sorted(
            by_bench[bench],
            key=lambda x: (x["prompt_strategy"], -x["execution_accuracy"]),
        )
        for r in sub:
            lines.append(
                f"| {r['model_id']} | {r['model_size_b']} | {r['model_type']} | "
                f"{r['prompt_strategy']} | {r['num_examples']} | "
                f"{r['execution_accuracy']:.4f} | {r['exact_match']:.4f} | "
                f"{r['valid_sql_rate']:.4f} | {r['avg_generation_time']:.2f} |"
            )
        lines.append("")
    Path(path).write_text("\n".join(lines))
    print(f"Wrote {path}")


def write_bar_chart(rows: list[dict], path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping chart")
        return

    # one grouped bar chart per benchmark
    by_bench: dict[str, list[dict]] = {}
    for r in rows:
        by_bench.setdefault(r["benchmark"], []).append(r)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    benches = sorted(by_bench)
    n_b = len(benches)
    fig, axes = plt.subplots(1, n_b, figsize=(7 * n_b, 5), squeeze=False)
    for ax, bench in zip(axes[0], benches):
        sub = by_bench[bench]
        # Build (model, strategy) -> EX
        models = sorted({r["model_id"] for r in sub},
                        key=lambda m: MODEL_META.get(m, (99, ""))[0])
        strategies = sorted({r["prompt_strategy"] for r in sub})
        x = range(len(models))
        width = 0.8 / max(len(strategies), 1)
        for i, strat in enumerate(strategies):
            ys = []
            for m in models:
                hits = [r for r in sub if r["model_id"] == m and r["prompt_strategy"] == strat]
                ys.append(hits[0]["execution_accuracy"] if hits else 0.0)
            offsets = [xi + i * width for xi in x]
            ax.bar(offsets, ys, width=width, label=strat)
        ax.set_xticks([xi + width * (len(strategies) - 1) / 2 for xi in x])
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_ylabel("Execution Accuracy")
        ax.set_title(bench.upper())
        ax.set_ylim(0, max(0.5, max((r["execution_accuracy"] for r in sub), default=0.1) * 1.2))
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions_dir", default="results/predictions")
    ap.add_argument("--csv_out", default="results/tables/baseline_comparison.csv")
    ap.add_argument("--md_out", default="results/tables/baseline_comparison.md")
    ap.add_argument("--fig_out", default="results/figures/baseline_ex_by_model.png")
    ap.add_argument("--no-bird-lora", action="store_true",
                    help="Skip the hard-coded BIRD LoRA cluster results")
    args = ap.parse_args()

    rows = load_predictions(args.predictions_dir)
    if not args.no_bird_lora:
        rows += add_bird_lora_rows()

    rows.sort(key=lambda r: (r["benchmark"], r["prompt_strategy"], -r["execution_accuracy"]))

    write_csv(rows, args.csv_out)
    write_markdown(rows, args.md_out)
    write_bar_chart(rows, args.fig_out)

    print(f"\nTotal runs included: {len(rows)}")


if __name__ == "__main__":
    main()
