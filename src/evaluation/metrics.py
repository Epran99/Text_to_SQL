"""
Evaluation metrics for Text-to-SQL.
- Execution Accuracy (EX): predicted SQL produces the same results as gold SQL.
- Exact Match (EM): predicted SQL string matches gold SQL exactly (after normalization).
- Valid SQL Rate (VR): percentage of predictions that are syntactically valid SQL.
"""

import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import sqlparse
from loguru import logger


def normalize_sql(sql: str) -> str:
    """Normalize SQL for comparison (lowercase, strip, collapse whitespace)."""
    sql = sql.strip().rstrip(";").strip()
    sql = sql.lower()
    sql = re.sub(r"\s+", " ", sql)
    # Normalize quotes
    sql = sql.replace('"', "'")
    return sql


def exact_match(predicted: str, gold: str) -> bool:
    """Check if predicted SQL matches gold SQL after normalization."""
    return normalize_sql(predicted) == normalize_sql(gold)


def is_valid_sql(sql: str) -> bool:
    """Check if a SQL string is syntactically parseable."""
    try:
        parsed = sqlparse.parse(sql)
        return len(parsed) > 0 and parsed[0].tokens is not None
    except Exception:
        return False


def execution_accuracy(
    predicted_sql: str,
    gold_sql: str,
    db_path: str,
    timeout: int = 30,
) -> bool:
    """Check if predicted SQL produces the same result set as gold SQL.

    Args:
        predicted_sql: The predicted SQL query.
        gold_sql: The gold/reference SQL query.
        db_path: Path to the SQLite database.
        timeout: Execution timeout in seconds.

    Returns:
        True if results match, False otherwise.
    """
    if not Path(db_path).exists():
        logger.warning(f"Database not found: {db_path}")
        return False

    try:
        # Open read-only + immutable: prevents lock contention when multiple
        # eval jobs read the same BIRD database concurrently on Ceph/NFS.
        # PRAGMA busy_timeout still works in read-only mode.
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        conn.execute(f"PRAGMA busy_timeout = {timeout * 1000}")
        cursor = conn.cursor()

        def _timeout_handler():
            conn.interrupt()

        timer = threading.Timer(float(timeout), _timeout_handler)
        timer.start()

        try:
            # Execute gold query
            cursor.execute(gold_sql)
            gold_results = set(map(tuple, cursor.fetchall()))

            # Execute predicted query
            cursor.execute(predicted_sql)
            predicted_results = set(map(tuple, cursor.fetchall()))
        finally:
            timer.cancel()
            conn.close()

        return gold_results == predicted_results

    except Exception as e:
        logger.debug(f"Execution error: {e}")
        return False


def compute_metrics(
    predictions: list[dict[str, Any]],
    db_base_path: str,
    skip_execution_accuracy: bool = False,
) -> dict[str, float]:
    """Compute all metrics over a set of predictions.

    Args:
        predictions: List of dicts with keys:
            'predicted_sql', 'gold_sql', 'db_id'.
        db_base_path: Base directory containing database files.
        skip_execution_accuracy: If True, skip EX and return None for that
            metric. Use this for benchmarks without SQLite databases (e.g.
            WikiSQL whose tables are not stored as per-table SQLite files).

    Returns:
        Dictionary of metric name -> score (0-1), or None for EX when
        skip_execution_accuracy=True.
    """
    total = len(predictions)
    if total == 0:
        return {"execution_accuracy": None if skip_execution_accuracy else 0.0,
                "exact_match": 0.0, "valid_sql_rate": 0.0}

    em_count = 0
    ex_count = 0
    valid_count = 0

    for pred in predictions:
        predicted = pred["predicted_sql"]
        gold = pred["gold_sql"]
        db_id = pred.get("db_id", "")

        # Valid SQL
        if is_valid_sql(predicted):
            valid_count += 1

        # Exact Match
        if exact_match(predicted, gold):
            em_count += 1

        # Execution Accuracy
        if not skip_execution_accuracy:
            db_path = str(Path(db_base_path) / db_id / f"{db_id}.sqlite")
            if execution_accuracy(predicted, gold, db_path):
                ex_count += 1

    return {
        "execution_accuracy": None if skip_execution_accuracy else ex_count / total,
        "exact_match": em_count / total,
        "valid_sql_rate": valid_count / total,
        "total_examples": total,
    }
