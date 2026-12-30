"""
Execution-based reward function for SQL RL training.

Reward shaping:
    1.0  - Predicted SQL executes AND result set matches gold SQL.
    0.3  - Predicted SQL is syntactically valid (executes without error)
           but result set differs from gold.
    0.0  - Predicted SQL is invalid / errors / times out.

The shaped intermediate reward (0.3 for valid-but-wrong) prevents complete
collapse early in training when most rollouts are wrong: it gives a signal
that "at least produce parseable SQL".
"""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path
from typing import Any


# Regex to lift the first SQL statement out of a model completion that may
# include extra prose or markdown fences.
_SQL_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql(text: str) -> str:
    """Best-effort extraction of a single SQL statement from model output.

    Handles SynSQL/CoT-style "<think>...</think><answer>SQL</answer>" output by
    pulling the <answer> content first. CRITICAL for GRPO on SynSQL-SFT'd
    adapters -- without this, every rollout's "SQL" would be the <think>
    reasoning text, reward would be ~0, and policy would never learn.
    """
    if not text:
        return ""

    # Isolate from <answer> tags first (SynSQL training format).
    ans = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.IGNORECASE | re.DOTALL)
    if ans:
        text = ans.group(1).strip()
    elif "<think>" in text.lower() or "<answer>" in text.lower():
        # Truncated mid-answer: drop completed <think> blocks, then take what
        # follows an open <answer>.
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
        open_ans = re.search(r"<answer>\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if open_ans:
            text = open_ans.group(1)
        text = text.strip()

    # Prefer fenced code block if present.
    m = _SQL_FENCE.search(text)
    if m:
        text = m.group(1)
    # Take everything up to the first semicolon, fall back to entire string.
    text = text.strip()
    if ";" in text:
        text = text.split(";", 1)[0]
    # Strip any trailing prose after a blank line.
    text = text.split("\n\n", 1)[0]
    return text.strip()


def _execute(sql: str, db_path: str, timeout_s: float = 5.0) -> tuple[bool, set | None]:
    """Run SQL with hard timeout, return (ok, result_set_or_None)."""
    if not sql or not Path(db_path).exists():
        return False, None
    try:
        # Read-only + immutable URI mode: disables POSIX locking and journal/
        # WAL creation. Required for safe concurrent reads on Ceph/NFS when
        # multiple GRPO jobs run in parallel against the same BIRD DB files.
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        conn.execute(f"PRAGMA busy_timeout = {int(timeout_s * 1000)}")
        cur = conn.cursor()

        timer = threading.Timer(timeout_s, conn.interrupt)
        timer.start()
        try:
            cur.execute(sql)
            rows = cur.fetchall()
        finally:
            timer.cancel()
            conn.close()
        return True, set(map(tuple, rows))
    except Exception:
        return False, None


def sql_execution_reward(
    predicted_sql: str,
    gold_sql: str,
    db_path: str,
    timeout_s: float = 5.0,
    invalid_reward: float = 0.0,
    valid_wrong_reward: float = 0.3,
    correct_reward: float = 1.0,
) -> float:
    """Compute scalar reward in {invalid_reward, valid_wrong_reward, correct_reward}.

    Args:
        predicted_sql: Raw model completion (will be SQL-extracted).
        gold_sql: Gold reference SQL.
        db_path: Absolute path to the SQLite database.
        timeout_s: Per-query execution timeout.

    Returns:
        Float reward.
    """
    pred = extract_sql(predicted_sql)
    if not pred:
        return invalid_reward

    pred_ok, pred_rows = _execute(pred, db_path, timeout_s)
    if not pred_ok:
        return invalid_reward

    gold_ok, gold_rows = _execute(gold_sql, db_path, timeout_s)
    if not gold_ok:
        # Bad gold (rare). Treat as parseable -> partial credit.
        return valid_wrong_reward

    if pred_rows == gold_rows:
        return correct_reward
    return valid_wrong_reward


def batch_sql_rewards(
    completions: list[str],
    gold_sqls: list[str],
    db_paths: list[str],
    **kwargs: Any,
) -> list[float]:
    """Vectorized reward for a batch of (completion, gold, db_path) triples."""
    assert len(completions) == len(gold_sqls) == len(db_paths), (
        f"Batch length mismatch: {len(completions)} / {len(gold_sqls)} / {len(db_paths)}"
    )
    return [
        sql_execution_reward(c, g, d, **kwargs)
        for c, g, d in zip(completions, gold_sqls, db_paths)
    ]
