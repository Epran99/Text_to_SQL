#!/usr/bin/env python3
"""E3: re-execute the CSC BIRD predictions to get set-based EX broken down by SQL
difficulty. The CSC prediction JSONs store predicted_sql / gold_sql / difficulty
but no per-example correctness, so we re-run them through the project's _execute
(the same executor CSC used) and compare result sets.

Run on the cluster (CPU only, needs the venv for src.training.sql_reward):
    source venv/bin/activate && python3 scripts/compute_e3_complexity.py

Writes results/tables/e3_csc_difficulty_bird.csv
       (model_name, difficulty, n, execution_accuracy)
"""
from __future__ import annotations
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.training.sql_reward import _execute

BENCH = "bird"          # the 'difficulty' field is BIRD's (simple/moderate/challenging)
TIMEOUT = 10.0

agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # model -> diff -> [correct, total]

files = sorted(glob.glob(f"results/predictions/*_{BENCH}_csc_*.json"))
print(f"{len(files)} CSC {BENCH} prediction files")
for fpath in files:
    with open(fpath) as fh:
        d = json.load(fh)
    model = d.get("model_name", fpath)
    base = f"data/raw/{BENCH}/database"
    for p in d.get("predictions", []):
        diff = p.get("difficulty", "unknown")
        db = p.get("db_id", "")
        dbp = f"{base}/{db}/{db}.sqlite"
        okp, rp = _execute(p.get("predicted_sql", ""), dbp, TIMEOUT)
        okg, rg = _execute(p.get("gold_sql", ""), dbp, TIMEOUT)
        ok = okp and okg and rp is not None and rg is not None and frozenset(rp) == frozenset(rg)
        agg[model][diff][1] += 1
        if ok:
            agg[model][diff][0] += 1
    print(f"  done {model}")

out = "results/tables/e3_csc_difficulty_bird.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model_name", "difficulty", "n", "execution_accuracy"])
    for model in agg:
        for diff, (c, t) in agg[model].items():
            w.writerow([model, diff, t, round(c / t, 4) if t else 0.0])
print(f"wrote {out}")
