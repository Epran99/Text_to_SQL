"""
Main inference script — run a model on a benchmark dataset.

Usage:
    python scripts/run_inference.py --model microsoft/phi-3-mini-4k-instruct \
                                    --benchmark spider \
                                    --prompt_strategy few_shot
"""

import argparse
import json
from pathlib import Path

import yaml
from loguru import logger

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import BenchmarkLoader
from src.data.preprocessor import DataPreprocessor
from src.models.slm_wrapper import SLMWrapper
from src.prompts.templates import PromptBuilder
from src.utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Run Text-to-SQL inference with selected models")
    parser.add_argument(
        "--model", type=str, required=True,
        help="HuggingFace model name (e.g., microsoft/phi-3-mini-4k-instruct)",
    )
    parser.add_argument(
        "--benchmark", type=str, default="spider",
        choices=["spider", "bird", "wikisql"],
        help="Benchmark dataset to use",
    )
    parser.add_argument(
        "--split", type=str, default="dev",
        help="Data split (train, dev, test)",
    )
    parser.add_argument(
        "--prompt_strategy", type=str, default="zero_shot",
        choices=["zero_shot", "few_shot", "chain_of_thought"],
        help="Prompting strategy",
    )
    parser.add_argument(
        "--quantization", type=str, default=None,
        choices=[None, "4bit", "8bit"],
        help="Quantization method",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=512,
        help="Maximum number of new tokens to generate",
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/predictions",
        help="Directory to save predictions",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit number of examples to process (for testing)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger()

    logger.info(f"Running inference: {args.model} on {args.benchmark}")

    # Load data
    loader = BenchmarkLoader("data/raw")
    examples = loader.load(args.benchmark, args.split)

    if args.limit:
        examples = examples[:args.limit]
        logger.info(f"Limited to {args.limit} examples")

    if not examples:
        logger.error("No examples loaded. Please check the data directory.")
        return

    # Load model
    model = SLMWrapper(
        model_name=args.model,
        quantization=args.quantization,
        max_new_tokens=args.max_new_tokens,
    )
    model.load()

    # Prepare components
    preprocessor = DataPreprocessor()
    prompt_builder = PromptBuilder()
    db_base_path = f"data/raw/{args.benchmark}/database"

    # Generate predictions
    predictions = []
    from tqdm import tqdm

    for example in tqdm(examples, desc="Generating SQL"):
        processed = preprocessor.prepare_example(example, db_base_path)

        prompt = prompt_builder.build_prompt(
            strategy=args.prompt_strategy,
            question=processed["normalized_question"],
            schema=processed["schema"],
        )

        predicted_sql = model.generate_sql(prompt)

        predictions.append({
            "question": example["question"],
            "gold_sql": example["query"],
            "predicted_sql": predicted_sql,
            "db_id": example.get("db_id", example.get("table_id", "")),
        })

    # Save predictions
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_short = args.model.split("/")[-1]
    output_file = output_dir / f"{model_short}_{args.benchmark}_{args.prompt_strategy}.json"

    results = {
        "model": args.model,
        "benchmark": args.benchmark,
        "split": args.split,
        "prompt_strategy": args.prompt_strategy,
        "total_examples": len(predictions),
        "predictions": predictions,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Predictions saved to {output_file}")


if __name__ == "__main__":
    main()
