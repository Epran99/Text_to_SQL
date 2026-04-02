"""
Evaluation pipeline — ties together data loading, model inference, and metric computation.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger
from tqdm import tqdm

from ..data.loader import BenchmarkLoader
from ..data.preprocessor import DataPreprocessor
from ..evaluation.metrics import compute_metrics
from ..models.base import BaseModel
from ..prompts.templates import PromptBuilder


class Evaluator:
    """End-to-end evaluation pipeline for Text-to-SQL models."""

    def __init__(
        self,
        model: BaseModel,
        benchmark: str,
        split: str = "dev",
        prompt_strategy: str = "zero_shot",
        data_dir: str = "data/raw",
        results_dir: str = "results",
        few_shot_examples: list[dict[str, Any]] | None = None,
    ):
        self.model = model
        self.benchmark = benchmark
        self.split = split
        self.prompt_strategy = prompt_strategy
        self.data_dir = data_dir
        self.results_dir = Path(results_dir)
        self.few_shot_examples = few_shot_examples

        self.loader = BenchmarkLoader(data_dir)
        self.preprocessor = DataPreprocessor()
        self.prompt_builder = PromptBuilder()

    def run(self) -> dict[str, Any]:
        """Run the full evaluation pipeline.

        Returns:
            Results dictionary with metrics and predictions.
        """
        logger.info(
            f"Starting evaluation: {self.model.model_name} on "
            f"{self.benchmark} ({self.split}) with {self.prompt_strategy}"
        )

        # 1. Load data
        examples = self.loader.load(self.benchmark, self.split)
        if not examples:
            logger.error("No examples loaded. Check data path.")
            return {}

        # 2. Preprocess and generate
        db_base_path = str(Path(self.data_dir) / self.benchmark / "database")
        predictions = []

        for example in tqdm(examples, desc="Generating SQL"):
            processed = self.preprocessor.prepare_example(example, db_base_path)

            prompt = self.prompt_builder.build_prompt(
                strategy=self.prompt_strategy,
                question=processed["normalized_question"],
                schema=processed["schema"],
                examples=self.few_shot_examples,
            )

            predicted_sql = self.model.generate_sql(prompt)

            predictions.append({
                "question": example["question"],
                "gold_sql": example["query"],
                "predicted_sql": predicted_sql,
                "db_id": example.get("db_id", example.get("table_id", "")),
                "prompt": prompt,
            })

        # 3. Compute metrics
        metrics = compute_metrics(predictions, db_base_path)

        # 4. Compile results
        results = {
            "model": self.model.model_name,
            "model_info": self.model.get_model_info(),
            "benchmark": self.benchmark,
            "split": self.split,
            "prompt_strategy": self.prompt_strategy,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
            "predictions": predictions,
        }

        # 5. Save results
        self._save_results(results)

        logger.info(f"Evaluation complete. Metrics: {metrics}")
        return results

    def _save_results(self, results: dict[str, Any]) -> None:
        """Save results to JSON."""
        self.results_dir.mkdir(parents=True, exist_ok=True)

        model_short = self.model.model_name.split("/")[-1]
        filename = (
            f"{model_short}_{self.benchmark}_{self.split}"
            f"_{self.prompt_strategy}_{datetime.now():%Y%m%d_%H%M%S}.json"
        )

        output_path = self.results_dir / "predictions" / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"Results saved to {output_path}")
