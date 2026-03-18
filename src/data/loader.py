"""
Dataset loader for Text-to-SQL benchmarks.
Supports Spider, BIRD, and WikiSQL.
"""

import json
from pathlib import Path
from typing import Any

from loguru import logger


class BenchmarkLoader:
    """Loads Text-to-SQL benchmark datasets."""

    SUPPORTED_BENCHMARKS = ["spider", "bird", "wikisql"]

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)

    def load(self, benchmark: str, split: str = "dev") -> list[dict[str, Any]]:
        """Load a benchmark dataset.

        Args:
            benchmark: Name of the benchmark ('spider', 'bird', 'wikisql').
            split: Data split ('train', 'dev', 'test').

        Returns:
            List of examples, each with 'question', 'query', 'db_id', etc.
        """
        if benchmark not in self.SUPPORTED_BENCHMARKS:
            raise ValueError(
                f"Unknown benchmark: {benchmark}. "
                f"Supported: {self.SUPPORTED_BENCHMARKS}"
            )

        loader_fn = getattr(self, f"_load_{benchmark}")
        return loader_fn(split)

    def _load_spider(self, split: str) -> list[dict[str, Any]]:
        """Load Spider benchmark."""
        spider_dir = self.data_dir / "spider"
        file_path = spider_dir / f"{split}.json"

        if not file_path.exists():
            logger.warning(f"Spider {split} file not found at {file_path}")
            return []

        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        examples = []
        for item in raw_data:
            examples.append({
                "question": item.get("question", ""),
                "query": item.get("query", ""),
                "db_id": item.get("db_id", ""),
                "benchmark": "spider",
                "difficulty": item.get("difficulty", "unknown"),
            })

        logger.info(f"Loaded {len(examples)} Spider {split} examples")
        return examples

    def _load_bird(self, split: str) -> list[dict[str, Any]]:
        """Load BIRD benchmark."""
        bird_dir = self.data_dir / "bird"
        file_path = bird_dir / f"{split}.json"

        if not file_path.exists():
            logger.warning(f"BIRD {split} file not found at {file_path}")
            return []

        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        examples = []
        for item in raw_data:
            examples.append({
                "question": item.get("question", ""),
                "query": item.get("SQL", ""),
                "db_id": item.get("db_id", ""),
                "benchmark": "bird",
                "evidence": item.get("evidence", ""),
                "difficulty": item.get("difficulty", "unknown"),
            })

        logger.info(f"Loaded {len(examples)} BIRD {split} examples")
        return examples

    def _load_wikisql(self, split: str) -> list[dict[str, Any]]:
        """Load WikiSQL benchmark."""
        wikisql_dir = self.data_dir / "wikisql"
        file_path = wikisql_dir / f"{split}.jsonl"

        if not file_path.exists():
            logger.warning(f"WikiSQL {split} file not found at {file_path}")
            return []

        examples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                examples.append({
                    "question": item.get("question", ""),
                    "query": item.get("sql", {}).get("human_readable", ""),
                    "table_id": item.get("table_id", ""),
                    "benchmark": "wikisql",
                })

        logger.info(f"Loaded {len(examples)} WikiSQL {split} examples")
        return examples

    def get_schema(self, benchmark: str, db_id: str) -> dict[str, Any]:
        """Load the database schema for a given database.

        Args:
            benchmark: Benchmark name.
            db_id: Database identifier.

        Returns:
            Schema dictionary with tables, columns, and types.
        """
        schema_dir = self.data_dir / benchmark / "database" / db_id
        schema_path = schema_dir / "schema.sql"

        if not schema_path.exists():
            logger.warning(f"Schema not found: {schema_path}")
            return {}

        with open(schema_path, "r", encoding="utf-8") as f:
            schema_sql = f.read()

        return {
            "db_id": db_id,
            "schema_sql": schema_sql,
            "path": str(schema_dir),
        }
