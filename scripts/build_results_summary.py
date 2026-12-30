"""Aggregate every available Text-to-SQL run into one tidy table + figures.

Sources (latest wins per key):
  • results/predictions/*.json  -> zero_shot, few_shot, chain_of_thought
  • results/tables/e1_bird_lora.csv         -> BIRD LoRA v1 (in-domain)
  • results/tables/e1_bird_lora-v2.csv      -> BIRD LoRA v2 (improved recipe)
  • results/tables/spider_with_bird_lora.csv     -> BIRD->Spider transfer v1
  • results/tables/spider_with_bird_lora-v2.csv  -> BIRD->Spider transfer v2

Outputs:
  • results/tables/all_results_summary.csv
  • results/figures/summary_ex_heatmap.png
  • results/figures/summary_best_per_model.png
  • results/figures/summary_finetuning_delta_bird.png
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "predictions"
TBL_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Known model sizes / types (single source of truth for the plot)
MODEL_META = {
    "gpt-neo-1.3b":     (1.3, "base"),
    "phi-1.5":          (1.5, "base"),
    "pythia-2.8b":      (2.8, "base"),
    "tinyllama-1.1b":   (1.1, "instruct"),
    "gemma-2b":         (2.0, "instruct"),
    "smollm2-1.7b":     (1.7, "instruct"),
    "qwen2.5-1.5b":     (1.5, "instruct"),
    "qwen2.5-3b":       (3.0, "instruct"),
    "phi-3-3.8b":       (3.8, "instruct"),
    "qwen2.5-coder-7b": (7.0, "llm"),
    "llama-3.1-8b":     (8.0, "llm"),
    "mistral-7b":       (7.0, "llm"),
}

STRATEGY_ALIASES = {
    "zero_shot": "zero_shot",
    "few_shot": "few_shot",
    "cot": "chain_of_thought",
    "chain_of_thought": "chain_of_thought",
}

# Filename: {model}_{benchmark}_{strategy_tokens..}_{YYYYMMDD}_{HHMMSS}.json
FNAME_RE = re.compile(r"^(?P<model>.+?)_(?P<bench>spider|bird|wikisql)_(?P<rest>.+?)_(?P<ts>\d{8}_\d{6})\.json$")


def parse_filename(fname: str):
    m = FNAME_RE.match(fname)
    if not m:
        return None
    rest = m.group("rest")
    # Skip LoRA preds; LoRA is aggregated from CSV tables which know the variant.
    if "lora" in rest:
        return None
    strat = STRATEGY_ALIASES.get(rest)
    if not strat:
        return None
    return {
        "model_id": m.group("model"),
        "benchmark": m.group("bench"),
        "strategy": strat,
        "timestamp": m.group("ts"),
    }


def load_predictions() -> pd.DataFrame:
    latest: dict[tuple, dict] = {}
    for path in PRED_DIR.glob("*.json"):
        meta = parse_filename(path.name)
        if not meta:
            continue
        key = (meta["model_id"], meta["benchmark"], meta["strategy"])
        prev = latest.get(key)
        if prev is None or meta["timestamp"] > prev["timestamp"]:
            meta["path"] = path
            latest[key] = meta

    rows = []
    for key, meta in latest.items():
        try:
            data = json.loads(meta["path"].read_text())
        except Exception as e:
            print(f"skip {meta['path'].name}: {e}")
            continue
        metrics = data.get("metrics", {})
        rows.append({
            "model_id": meta["model_id"],
            "benchmark": meta["benchmark"],
            "strategy": meta["strategy"],
            "execution_accuracy": metrics.get("execution_accuracy"),
            "exact_match": metrics.get("exact_match"),
            "valid_sql_rate": metrics.get("valid_sql_rate"),
            "num_examples": metrics.get("total_examples"),
            "avg_generation_time": metrics.get("avg_generation_time"),
            "source": meta["path"].name,
        })
    return pd.DataFrame(rows)


def load_lora_tables() -> pd.DataFrame:
    files = [
        ("e1_bird_lora.csv",            "lora_v1",  "bird"),
        ("e1_bird_lora-v2.csv",         "lora_v2",  "bird"),
        ("spider_with_bird_lora.csv",   "lora_v1_transfer", "spider"),
        ("spider_with_bird_lora-v2.csv","lora_v2_transfer", "spider"),
    ]
    frames = []
    for fname, strat, bench in files:
        p = TBL_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df.rename(columns={"prompt_strategy": "orig_strategy"})
        df["strategy"] = strat
        df["benchmark"] = bench
        df["source"] = fname
        frames.append(df[[
            "model_id", "benchmark", "strategy", "execution_accuracy",
            "exact_match", "valid_sql_rate", "num_examples",
            "avg_generation_time", "source",
        ]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    df_pred = load_predictions()
    df_lora = load_lora_tables()
    df = pd.concat([df_pred, df_lora], ignore_index=True)

    df["size_b"] = df["model_id"].map(lambda m: MODEL_META.get(m, (np.nan, "?"))[0])
    df["model_type"] = df["model_id"].map(lambda m: MODEL_META.get(m, (np.nan, "?"))[1])

    df = df.sort_values(["benchmark", "strategy", "size_b", "model_id"])
    out_csv = TBL_DIR / "all_results_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}  ({len(df)} rows)")

    # ------------- PLOT 1: EX heatmap (model x [bench|strategy]) -------------
    df["col"] = df["benchmark"].str.upper() + " · " + df["strategy"]
    pivot = df.pivot_table(index="model_id", columns="col", values="execution_accuracy", aggfunc="max")

    # order rows by (type, size)
    ordered_models = sorted(pivot.index, key=lambda m: (MODEL_META.get(m, (99, "z"))[1], MODEL_META.get(m, (99, "z"))[0]))
    pivot = pivot.loc[ordered_models]
    col_order = sorted(pivot.columns, key=lambda c: (c.split(" · ")[0], c.split(" · ")[1]))
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(pivot.columns) + 4), 0.45 * len(pivot.index) + 2))
    im = ax.imshow(pivot.values * 100, cmap="viridis", aspect="auto", vmin=0, vmax=70)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.1f}", ha="center", va="center",
                        color="white" if v < 0.35 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Execution Accuracy (%)")
    ax.set_title("Execution Accuracy across Models × Benchmark · Strategy")
    fig.tight_layout()
    p1 = FIG_DIR / "summary_ex_heatmap.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print(f"Wrote {p1}")

    # ------------- PLOT 2: Best EX per model per benchmark -------------
    best = df.groupby(["model_id", "benchmark"], as_index=False)["execution_accuracy"].max()
    best_pivot = best.pivot(index="model_id", columns="benchmark", values="execution_accuracy")
    best_pivot = best_pivot.loc[[m for m in ordered_models if m in best_pivot.index]]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(best_pivot) + 2))
    x = np.arange(len(best_pivot))
    width = 0.27
    for i, bench in enumerate(best_pivot.columns):
        vals = best_pivot[bench].values * 100
        ax.barh(x + (i - 1) * width, vals, height=width, label=bench)
    ax.set_yticks(x)
    ax.set_yticklabels(best_pivot.index)
    ax.invert_yaxis()
    ax.set_xlabel("Best Execution Accuracy (%) — across all strategies")
    ax.set_title("Best EX per model per benchmark (zero/few/CoT/LoRA)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p2 = FIG_DIR / "summary_best_per_model.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print(f"Wrote {p2}")

    # ------------- PLOT 3: Fine-tuning delta on BIRD -------------
    bird = df[df.benchmark == "bird"]
    pv = bird.pivot_table(index="model_id", columns="strategy",
                          values="execution_accuracy", aggfunc="max")
    cols_keep = [c for c in ["zero_shot", "few_shot", "chain_of_thought", "lora_v1", "lora_v2"] if c in pv.columns]
    pv = pv[cols_keep]
    pv = pv.loc[[m for m in ordered_models if m in pv.index]]

    fig, ax = plt.subplots(figsize=(11, 0.5 * len(pv) + 2))
    x = np.arange(len(pv))
    width = 0.8 / len(cols_keep)
    for i, col in enumerate(cols_keep):
        vals = pv[col].values * 100
        ax.bar(x + (i - (len(cols_keep) - 1) / 2) * width, vals, width=width, label=col)
    ax.set_xticks(x)
    ax.set_xticklabels(pv.index, rotation=35, ha="right")
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title("BIRD-dev: zero-shot vs. few-shot vs. CoT vs. LoRA (v1/v2)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p3 = FIG_DIR / "summary_finetuning_delta_bird.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    print(f"Wrote {p3}")

    # ------------- Print top-line summary -------------
    print("\n=== Quick summary (best EX% per model per benchmark) ===")
    print((best_pivot * 100).round(2).to_string())


if __name__ == "__main__":
    main()
