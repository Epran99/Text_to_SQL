<<<<<<< HEAD
# Exploring Ability of SLMs in Database Study

> Master's Thesis Project

## Overview

This project investigates the capabilities of **Small Language Models (SLMs)** on database-related tasks, with a primary focus on **Text-to-SQL generation**. We evaluate how well compact, efficient models (e.g., Phi, Gemma, Qwen, Mistral) perform compared to larger counterparts on standard benchmarks.

## Research Questions

1. How do SLMs perform on Text-to-SQL benchmarks (Spider, BIRD, WikiSQL) compared to LLMs?
2. What prompting strategies (zero-shot, few-shot, chain-of-thought) are most effective for SLMs?
3. How do SLMs handle complex SQL features (JOINs, subqueries, aggregations, nested queries)?
4. What is the trade-off between model size and SQL generation accuracy?

## Project Structure

```
text_sql/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── config/
│   └── config.yaml                  # Global configuration
├── data/
│   ├── raw/                         # Raw benchmark datasets
│   ├── processed/                   # Preprocessed data
│   └── schemas/                     # Database schemas
├── src/
│   ├── data/                        # Data loading & preprocessing
│   ├── models/                      # Model wrappers & interfaces
│   ├── prompts/                     # Prompt templates
│   ├── evaluation/                  # Metrics & evaluation pipeline
│   └── utils/                       # Utilities (DB, logging, etc.)
├── scripts/
│   ├── run_inference.py             # Run model inference
│   └── run_evaluation.py           # Evaluate generated SQL
├── notebooks/                       # Jupyter notebooks for exploration
├── experiments/                     # Experiment configs & logs
├── results/
│   ├── figures/                     # Plots and visualizations
│   └── tables/                      # Result tables
└── tests/                           # Unit tests
```

## Benchmarks

| Benchmark | Description | Size |
|-----------|-------------|------|
| [Spider](https://yale-lily.github.io/spider) | Cross-database complex Text-to-SQL | 10,181 questions, 200 databases |
| [BIRD](https://bird-bench.github.io/) | Big Bench for Large-Scale Database Grounded Text-to-SQL | 12,751 questions, 95 databases |
| [WikiSQL](https://github.com/salesforce/WikiSQL) | Single-table Text-to-SQL | 80,654 questions |

## Models Under Study

| Model | Size | Source |
|-------|------|--------|
| GPT-Neo (EleutherAI) | 1.3B | `EleutherAI/gpt-neo-1.3B` |
| Pythia (EleutherAI) | 2.8B | `EleutherAI/pythia-2.8b` |
| TinyLlama | 1.1B | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| Zephyr (HuggingFace) | 7B | `HuggingFaceH4/zephyr-7b-beta` |
| Gemma (Google) | 2B | `google/gemma-2b-it` |
| Phi-1.5 (Microsoft) | 1.5B | `microsoft/phi-1_5` |
| Open-LLaMA | 3B | `openlm-research/open_llama_3b` |
| Phi-3 (Microsoft) | 3.8B | `microsoft/phi-3-mini-4k-instruct` |

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

## Experiment Plan

See [`experiments/experiment_plan.yaml`](experiments/experiment_plan.yaml) for full details.

| Exp. | Name | Goal | Runs |
|------|------|------|------|
| **E1** | Main Benchmark Comparison | RQ1 — Overall SLM ability on Text-to-SQL | 8 models × 3 benchmarks × zero-shot = **24** |
| **E2** | Prompting Strategy Ablation | RQ2 — Best prompting approach for SLMs | 8 models × 3 strategies × Spider = **24** |
| **E3** | SQL Complexity Analysis | RQ3 — Performance by difficulty & SQL features | Analysis on E1 results |
| **E4** | Scaling Analysis | RQ4 — Model size vs. accuracy trade-off | Analysis on E1 results |
| **E5** | Base vs. Instruction-Tuned | Impact of instruction tuning | Analysis on E1+E2 results |
| **E6** | Error Analysis | Categorize failure modes | Manual + automated classification |

**Phase 1 (GPU):** E1 + E2 → 48 inference runs  
**Phase 2 (CPU):** E3–E6 → post-hoc analysis on saved predictions

## Usage

```bash
# Download benchmarks
python scripts/download_data.py --all

# Run E1: Main benchmark comparison (all models × all benchmarks)
python scripts/run_experiment.py --experiment E1

# Run E1 for a single model (for testing)
python scripts/run_experiment.py --experiment E1 --model tinyllama-1.1b --limit 50

# Run E2: Prompting ablation (all models × 3 strategies × Spider)
python scripts/run_experiment.py --experiment E2

# Run post-hoc analyses (after E1 + E2 are done)
python scripts/run_analysis.py --all

# Evaluate a single predictions file
python scripts/run_evaluation.py --predictions results/predictions/phi-3_spider_zero_shot.json --benchmark spider
```

## License

This project is for academic research purposes (Master's Thesis).
=======
# Text_to_SQL
>>>>>>> ee5a99002a6c1b80578385a1039f0a18d5fa79c6
