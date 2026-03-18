"""Save WikiSQL from HuggingFace to local JSONL files."""

import json
from pathlib import Path
from datasets import load_dataset

wikisql_dir = Path("data/raw/wikisql")
wikisql_dir.mkdir(parents=True, exist_ok=True)

print("Loading WikiSQL from HuggingFace (htriedman/wikisql)...")
ds = load_dataset("htriedman/wikisql")

split_map = {
    "train": "train",
    "validation": "dev",
    "test": "test",
}

for hf_split, local_name in split_map.items():
    if hf_split not in ds:
        continue

    out_path = wikisql_dir / f"{local_name}.jsonl"
    count = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for item in ds[hf_split]:
            record = {
                "question": item["input"],
                "sql": {"human_readable": item["output"]},
                "table_id": "",
                "instruction": item["instruction"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"  Saved {count} examples to {out_path.name}")

print("WikiSQL download complete!")
