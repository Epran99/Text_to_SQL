"""Visualize BIRD difficulty breakdown (E3) from CSV."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load the data
csv_path = Path("results/tables/e3_csc_difficulty_bird.csv")
df = pd.read_csv(csv_path)

# Clean up model names for readability
df["model_short"] = df["model_name"].str.replace(
    r".*/", "", regex=True
).str.replace(
    r"-instruct|-it|-Instruct", "", regex=True
)

# Create output directory
fig_dir = Path("results/figures")
fig_dir.mkdir(parents=True, exist_ok=True)

# ============ PLOT 1: Grouped bar chart ============
fig, ax = plt.subplots(figsize=(14, 7))
df_pivot = df.pivot(index="model_short", columns="difficulty", values="execution_accuracy")
df_pivot = df_pivot[["simple", "moderate", "challenging"]]  # order columns

df_pivot.plot(kind="bar", ax=ax, width=0.8)
ax.set_ylabel("Execution Accuracy", fontsize=12)
ax.set_xlabel("Model", fontsize=12)
ax.set_title("BIRD-dev Execution Accuracy by Difficulty Level", fontsize=14, fontweight="bold")
ax.legend(title="Difficulty", loc="upper right")
ax.grid(axis="y", alpha=0.3)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout()
fig.savefig(fig_dir / "e3_difficulty_grouped_bar.png", dpi=150)
plt.close(fig)
print("✓ e3_difficulty_grouped_bar.png")

# ============ PLOT 2: Line plot (degradation) ============
fig, ax = plt.subplots(figsize=(12, 7))
for model in df["model_short"].unique():
    model_data = df[df["model_short"] == model].sort_values("difficulty", 
                                                              key=lambda x: x.map({"simple": 0, "moderate": 1, "challenging": 2}))
    ax.plot(model_data["difficulty"], model_data["execution_accuracy"], 
            marker="o", label=model, linewidth=2, markersize=8)

ax.set_ylabel("Execution Accuracy", fontsize=12)
ax.set_xlabel("Difficulty Level", fontsize=12)
ax.set_title("Performance Degradation Across BIRD Difficulty Levels", fontsize=14, fontweight="bold")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(fig_dir / "e3_difficulty_lines.png", dpi=150)
plt.close(fig)
print("✓ e3_difficulty_lines.png")

# ============ PLOT 3: Heatmap (model × difficulty) ============
fig, ax = plt.subplots(figsize=(8, 10))
heatmap_data = df.pivot(index="model_short", columns="difficulty", values="execution_accuracy")
heatmap_data = heatmap_data[["simple", "moderate", "challenging"]]  # order

sns.heatmap(heatmap_data, annot=True, fmt=".2%", cmap="RdYlGn", 
            cbar_kws={"label": "Execution Accuracy"}, ax=ax, vmin=0, vmax=0.5)
ax.set_title("BIRD-dev Execution Accuracy Heatmap (Model × Difficulty)", 
             fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "e3_difficulty_heatmap.png", dpi=150)
plt.close(fig)
print("✓ e3_difficulty_heatmap.png")

# ============ PLOT 4: Degradation ratio (simple → challenging) ============
fig, ax = plt.subplots(figsize=(11, 6))
degradation = []
models = []
for model in df["model_short"].unique():
    model_df = df[df["model_short"] == model]
    simple_acc = model_df[model_df["difficulty"] == "simple"]["execution_accuracy"].values[0]
    challenging_acc = model_df[model_df["difficulty"] == "challenging"]["execution_accuracy"].values[0]
    degrad_ratio = (simple_acc - challenging_acc) / simple_acc if simple_acc > 0 else 0
    degradation.append(degrad_ratio)
    models.append(model)

degrad_df = pd.DataFrame({"model": models, "degradation_ratio": degradation}).sort_values("degradation_ratio", ascending=False)
colors = ["#d62728" if x > 0.7 else "#ff7f0e" if x > 0.5 else "#2ca02c" for x in degrad_df["degradation_ratio"]]

ax.barh(degrad_df["model"], degrad_df["degradation_ratio"], color=colors)
ax.set_xlabel("Degradation Ratio (simple→challenging)", fontsize=12)
ax.set_title("Model Robustness to Question Difficulty\n(lower = more robust)", 
             fontsize=14, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
for i, v in enumerate(degrad_df["degradation_ratio"]):
    ax.text(v + 0.02, i, f"{v:.1%}", va="center")
fig.tight_layout()
fig.savefig(fig_dir / "e3_difficulty_degradation.png", dpi=150)
plt.close(fig)
print("✓ e3_difficulty_degradation.png")

# Print summary stats
print("\n" + "="*60)
print("SUMMARY: Execution Accuracy by Difficulty")
print("="*60)
summary = df.groupby("difficulty")["execution_accuracy"].agg(["mean", "median", "std"])
print(summary.round(3))

print("\nBest models per difficulty:")
for diff in ["simple", "moderate", "challenging"]:
    best = df[df["difficulty"] == diff].nlargest(1, "execution_accuracy")
    print(f"  {diff:12} → {best['model_short'].values[0]:20} ({best['execution_accuracy'].values[0]:.2%})")
