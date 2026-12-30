#!/usr/bin/env python3
"""Generate thesis figures from the results/tables/*.csv files.

Standalone: only matplotlib + csv (no torch / project imports), so it runs on the
cluster front-end in seconds:
    source venv/bin/activate && python3 scripts/make_thesis_figures.py

Each figure is written as PNG (preview) + PDF (LaTeX \\includegraphics) to
results/figures/thesis/. Robust to missing tables: a figure that can't find its
data prints a [skip] and the rest still build.
"""
from __future__ import annotations
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLES = Path("results/tables")
OUT = Path("results/figures/thesis")
OUT.mkdir(parents=True, exist_ok=True)

# short_id, display, size_b, hf_name (csc_results_all uses hf_name), tier
MODELS = [
    ("tinyllama-1.1b",   "TinyLlama-1.1B",   1.1, "TinyLlama/TinyLlama-1.1B-Chat-v1.0",   "slm"),
    ("gpt-neo-1.3b",     "GPT-Neo-1.3B",     1.3, "EleutherAI/gpt-neo-1.3B",              "slm"),
    ("phi-1.5",          "Phi-1.5",          1.5, "microsoft/phi-1_5",                    "slm"),
    ("qwen2.5-1.5b",     "Qwen2.5-1.5B",     1.5, "Qwen/Qwen2.5-1.5B-Instruct",           "slm"),
    ("smollm2-1.7b",     "SmolLM2-1.7B",     1.7, "HuggingFaceTB/SmolLM2-1.7B-Instruct",  "slm"),
    ("gemma-2b",         "Gemma-2B",         2.0, "google/gemma-2b-it",                   "slm"),
    ("pythia-2.8b",      "Pythia-2.8B",      2.8, "EleutherAI/pythia-2.8b",               "slm"),
    ("qwen2.5-3b",       "Qwen2.5-3B",       3.0, "Qwen/Qwen2.5-3B-Instruct",             "slm"),
    ("phi-3-3.8b",       "Phi-3-3.8B",       3.8, "microsoft/phi-3-mini-4k-instruct",     "slm"),
    ("qwen2.5-coder-7b", "Qwen2.5-Coder-7B", 7.0, None,                                   "llm"),
    ("llama-3.1-8b",     "Llama-3.1-8B",     8.0, None,                                   "llm"),
]
DISPLAY = {s: d for s, d, *_ in MODELS}
SIZE = {s: z for s, _, z, *_ in MODELS}
HF_TO_SHORT = {hf: s for s, _, _, hf, _ in MODELS if hf}
SLM_ORDER = [s for s, _, _, _, t in MODELS if t == "slm"]
LLMS = [s for s, _, _, _, t in MODELS if t == "llm"]


def norm(name: str) -> str:
    name = (name or "").strip()
    return HF_TO_SHORT.get(name, name)


def load(fname, benchmark=None, strategy=None, value="execution_accuracy", scale=100.0):
    """Return {short_id: value*scale} from a results CSV, optionally filtered."""
    path = TABLES / fname
    out = {}
    if not path.exists():
        print(f"  [skip] {fname} not found")
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            kc = "model_name" if "model_name" in row else "model_id"
            mid = norm(row.get(kc, ""))
            if benchmark and row.get("benchmark") != benchmark:
                continue
            if strategy:
                # all_results_summary uses 'strategy'; e1/e2 tables use 'prompt_strategy'
                sc = row.get("prompt_strategy", row.get("strategy"))
                if sc != strategy:
                    continue
            try:
                out[mid] = float(row.get(value)) * scale
            except (TypeError, ValueError):
                continue
    return out


def load_glob(pattern, benchmark=None, strategy=None, value="execution_accuracy", scale=100.0):
    """Merge {short_id: value} across every results/tables file matching pattern."""
    out = {}
    for path in sorted(TABLES.glob(pattern)):
        out.update(load(path.name, benchmark, strategy, value, scale))
    return out


def save(fig, name):
    fig.tight_layout()
    for ext, dpi in (("png", 150), ("pdf", None)):
        fig.savefig(OUT / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {name}.png / .pdf")


# 1 -- CSC accuracy by model (BIRD vs Spider) ---------------------------------
def fig1_csc_bars():
    b = load("csc_results_all.csv", benchmark="bird")
    s = load("csc_results_all.csv", benchmark="spider")
    models = [m for m in SLM_ORDER if m in b or m in s]
    if not models:
        return
    x = range(len(models)); w = 0.4
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar([i - w / 2 for i in x], [b.get(m, 0) for m in models], w, label="BIRD", color="#4C72B0")
    ax.bar([i + w / 2 for i in x], [s.get(m, 0) for m in models], w, label="Spider", color="#DD8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels([DISPLAY[m] for m in models], rotation=30, ha="right")
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_title("CSC execution accuracy by model (SFT → GRPO → CSC)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig1_csc_by_model")


# 2 -- pipeline ladder: base -> SynSQL-SFT -> CSC (BIRD), models with full data
def fig2_ladder():
    base = load("all_results_summary.csv", benchmark="bird", strategy="zero_shot")
    sft = load("e1_bird_synsql.csv", benchmark="bird")
    csc = load("csc_results_all.csv", benchmark="bird")
    models = [m for m in SLM_ORDER if m in base and m in sft and m in csc]
    if len(models) < 2:
        print("  [skip] ladder: not enough overlapping models")
        return
    stages = ["Base\n(zero-shot)", "SynSQL-SFT", "CSC"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in models:
        ax.plot(stages, [base[m], sft[m], csc[m]], marker="o", alpha=0.45, lw=1.2, label=DISPLAY[m])
    avg = [statistics.mean([base[m] for m in models]),
           statistics.mean([sft[m] for m in models]),
           statistics.mean([csc[m] for m in models])]
    ax.plot(stages, avg, marker="s", color="black", lw=3, label="Mean", zorder=5)
    ax.set_ylabel("BIRD execution accuracy (%)")
    ax.set_title(f"Pipeline lift on BIRD: base → SynSQL-SFT → CSC ({len(models)} Group-B SLMs)")
    ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig2_pipeline_ladder_bird")


# 3 -- scaling: CSC accuracy vs model size ------------------------------------
def fig3_scaling():
    b = load("csc_results_all.csv", benchmark="bird")
    s = load("csc_results_all.csv", benchmark="spider")
    models = [m for m in SLM_ORDER if m in b and m in s]
    if not models:
        return
    sizes = [SIZE[m] for m in models]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(sizes, [b[m] for m in models], s=70, color="#4C72B0", label="BIRD")
    ax.scatter(sizes, [s[m] for m in models], s=70, color="#DD8452", label="Spider")
    for m, z in zip(models, sizes):
        ax.annotate(DISPLAY[m], (z, s[m]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Model size (billion parameters)")
    ax.set_ylabel("CSC execution accuracy (%)")
    ax.set_title("Scaling: CSC accuracy vs model size")
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, "fig3_scaling")


# 4 -- BIRD vs Spider scatter (CSC) -------------------------------------------
def fig4_bird_vs_spider():
    b = load("csc_results_all.csv", benchmark="bird")
    s = load("csc_results_all.csv", benchmark="spider")
    models = [m for m in SLM_ORDER if m in b and m in s]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.scatter([b[m] for m in models], [s[m] for m in models], s=70, color="#55A868")
    for m in models:
        ax.annotate(DISPLAY[m], (b[m], s[m]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("BIRD CSC execution accuracy (%)")
    ax.set_ylabel("Spider CSC execution accuracy (%)")
    ax.set_title("CSC: Spider is consistently easier than BIRD")
    ax.grid(alpha=0.3)
    save(fig, "fig4_bird_vs_spider")


# 5 -- prompting x fine-tuning for the LLMs (Spider) --------------------------
def fig5_prompting_finetune():
    strat_x = ["zero-shot", "few-shot", "CoT"]
    base = [load("all_results_summary.csv", benchmark="spider", strategy=st)
            for st in ("zero_shot", "few_shot", "chain_of_thought")]
    lora = [load("e1_spider_lora_llm.csv", benchmark="spider"),
            load("e2_few_shot_spider_lora_llm.csv"),
            load("e2_chain_of_thought_spider_lora_llm.csv")]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = {"llama-3.1-8b": "#4C72B0", "qwen2.5-coder-7b": "#DD8452"}
    plotted = False
    for m in LLMS:
        by = [d.get(m) for d in base]
        ly = [d.get(m) for d in lora]
        if all(v is not None for v in by):
            ax.plot(strat_x, by, marker="o", ls="-", color=colors[m], label=f"{DISPLAY[m]} base")
            plotted = True
        if all(v is not None for v in ly):
            ax.plot(strat_x, ly, marker="s", ls="--", color=colors[m], label=f"{DISPLAY[m]} +LoRA")
            plotted = True
    if not plotted:
        print("  [skip] prompting x finetune: missing data")
        plt.close(fig); return
    ax.set_ylabel("Spider execution accuracy (%)")
    ax.set_title("Prompting helps the base model but hurts the fine-tuned one")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig5_prompting_x_finetune_spider")


# 6 -- SLM+CSC vs LLM on Spider (by size) -------------------------------------
def fig6_slm_csc_vs_llm():
    csc = load("csc_results_all.csv", benchmark="spider")
    llm_zero = load("all_results_summary.csv", benchmark="spider", strategy="zero_shot")
    fig, ax = plt.subplots(figsize=(11, 5))
    order = [m for m in SLM_ORDER if m in csc] + [m for m in LLMS if m in llm_zero]
    if not order:
        return
    vals = [csc.get(m, llm_zero.get(m, 0)) for m in order]
    colors = ["#4C72B0" if m in SLM_ORDER else "#C44E52" for m in order]
    x = range(len(order))
    ax.bar(x, vals, color=colors)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{DISPLAY[m]}\n({SIZE[m]:.1f}B)" for m in order], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Spider execution accuracy (%)")
    ax.set_title("SLMs with full pipeline (CSC, blue) vs LLM zero-shot (red)")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig6_slm_csc_vs_llm_spider")


# 7 -- end-to-end lift base -> CSC for ALL 9 SLMs (BIRD) ----------------------
def fig7_lift_all9():
    base = load("all_results_summary.csv", benchmark="bird", strategy="zero_shot")
    csc = load("csc_results_all.csv", benchmark="bird")
    models = [m for m in SLM_ORDER if m in base and m in csc]
    if len(models) < 2:
        print("  [skip] lift_all9: not enough models")
        return
    stages = ["Base\n(zero-shot)", "CSC"]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for m in models:
        ax.plot(stages, [base[m], csc[m]], marker="o", alpha=0.6, lw=1.5, label=DISPLAY[m])
        ax.annotate(f"+{csc[m] - base[m]:.0f}", (1, csc[m]), fontsize=7,
                    xytext=(6, -2), textcoords="offset points")
    avg = [statistics.mean([base[m] for m in models]), statistics.mean([csc[m] for m in models])]
    ax.plot(stages, avg, marker="s", color="black", lw=3, label="Mean", zorder=5)
    ax.set_ylabel("BIRD execution accuracy (%)")
    ax.set_title("End-to-end pipeline lift (base → CSC), all 9 SLMs")
    ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig7_lift_base_to_csc_all9")


# 8 -- SLM prompting x fine-tuning (BIRD): does the LLM pattern hold? ----------
def fig8_slm_prompting():
    strat_x = ["zero-shot", "few-shot", "CoT"]
    base = [load("all_results_summary.csv", benchmark="bird", strategy=st)
            for st in ("zero_shot", "few_shot", "chain_of_thought")]
    lora = [load("e1_bird_lora.csv", benchmark="bird"),                                  # lora_zero_shot
            load_glob("e2_lora_slm_*.csv", benchmark="bird", strategy="few_shot"),
            load_glob("e2_lora_slm_*.csv", benchmark="bird", strategy="chain_of_thought")]
    models = [m for m in SLM_ORDER if all(m in d for d in base) and all(m in d for d in lora)]
    if len(models) < 2:
        print("  [skip] slm_prompting: not enough models with full data")
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in models:  # faint individual lines for spread
        ax.plot(strat_x, [d[m] for d in base], color="#4C72B0", alpha=0.18, lw=1)
        ax.plot(strat_x, [d[m] for d in lora], color="#DD8452", alpha=0.18, lw=1, ls="--")
    mb = [statistics.mean([d[m] for m in models]) for d in base]
    ml = [statistics.mean([d[m] for m in models]) for d in lora]
    ax.plot(strat_x, mb, marker="o", color="#4C72B0", lw=3, label=f"Base (mean of {len(models)} SLMs)")
    ax.plot(strat_x, ml, marker="s", ls="--", color="#DD8452", lw=3, label=f"+LoRA (mean of {len(models)} SLMs)")
    ax.set_ylabel("BIRD execution accuracy (%)")
    ax.set_title("SLMs on BIRD: zero-shot is best for both tiers (prompting hurts)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "fig8_slm_prompting_x_finetune_bird")


# 9 -- E7 accuracy vs latency tradeoff (real base latency) --------------------
def fig9_compute_cost():
    ex = load("all_results_summary.csv", benchmark="bird", strategy="zero_shot")
    lat = load("all_results_summary.csv", benchmark="bird", strategy="zero_shot",
               value="avg_generation_time", scale=1.0)
    models = [m for m in (SLM_ORDER + LLMS) if m in ex and m in lat]
    if not models:
        print("  [skip] compute_cost: no latency data")
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m in models:
        c = "#C44E52" if m in LLMS else "#4C72B0"
        ax.scatter(lat[m], ex[m], s=70, color=c)
        ax.annotate(DISPLAY[m], (lat[m], ex[m]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Avg generation time per query (s) — single greedy pass")
    ax.set_ylabel("BIRD execution accuracy (%)")
    ax.set_title("Accuracy vs latency (base zero-shot; CSC adds ~16× generation cost)")
    ax.grid(alpha=0.3)
    save(fig, "fig9_accuracy_vs_latency")


# 10 -- E3 SQL-complexity breakdown (CSC, BIRD) -------------------------------
def fig10_complexity():
    path = TABLES / "e3_csc_difficulty_bird.csv"
    if not path.exists():
        print("  [skip] e3 complexity: results/tables/e3_csc_difficulty_bird.csv not built yet")
        return
    agg = defaultdict(lambda: [0.0, 0])  # difficulty -> [sum_ex, count]
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                ex = float(row["execution_accuracy"]) * 100
            except (TypeError, ValueError):
                continue
            agg[row["difficulty"]][0] += ex
            agg[row["difficulty"]][1] += 1
    order = [d for d in ("simple", "moderate", "challenging") if d in agg]
    order += [d for d in agg if d not in order]
    if not order:
        print("  [skip] e3 complexity: no rows")
        return
    means = [agg[d][0] / agg[d][1] for d in order]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.bar(order, means, color="#8172B3", width=0.55)
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    ax.set_ylabel("CSC execution accuracy (%)")
    ax.set_title("E3: CSC accuracy by BIRD SQL difficulty (mean over models)")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig10_complexity_bird")


if __name__ == "__main__":
    print(f"Writing figures to {OUT}/")
    for fn in (fig1_csc_bars, fig2_ladder, fig3_scaling, fig4_bird_vs_spider,
               fig5_prompting_finetune, fig6_slm_csc_vs_llm, fig7_lift_all9,
               fig8_slm_prompting, fig9_compute_cost, fig10_complexity):
        try:
            fn()
        except Exception as e:  # noqa
            print(f"  [error] {fn.__name__}: {type(e).__name__}: {e}")
    print("Done.")
