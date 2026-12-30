"""
Pre-download the instruction-tuning datasets so SLURM workers can read them
from the HuggingFace cache instead of hitting the network.

Run this once on a machine with internet access (login node) before submitting
the SLURM jobs. Cache lives under $HF_HOME (default ~/.cache/huggingface) and
must be on a filesystem visible to the compute nodes.

Usage:
    python scripts/prefetch_instruct_datasets.py
"""

from __future__ import annotations

import os
import sys

from datasets import load_dataset
from loguru import logger


DATASETS = [
    ("databricks/databricks-dolly-15k", "train"),
    ("yahma/alpaca-cleaned", "train"),
    ("sahil2801/CodeAlpaca-20k", "train"),
]


def main() -> int:
    cache_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    logger.info(f"HF cache root: {cache_home}")

    failed: list[str] = []
    for repo, split in DATASETS:
        logger.info(f"Fetching {repo} [{split}] ...")
        try:
            ds = load_dataset(repo, split=split)
            logger.info(f"  OK  {repo}: {len(ds)} rows")
        except Exception as e:
            logger.error(f"  FAIL {repo}: {e}")
            failed.append(repo)

    if failed:
        logger.error(f"Failed to fetch {len(failed)} dataset(s): {failed}")
        return 1
    logger.info("All instruction-tuning datasets cached.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
