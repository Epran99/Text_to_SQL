"""
Database utility functions for Text-to-SQL evaluation.
"""

import sqlite3
from pathlib import Path
from typing import Any

from loguru import logger


def execute_sql(db_path: str, sql: str, timeout: int = 30) -> list[tuple]:
    """Execute a SQL query and return results.

    Args:
        db_path: Path to the SQLite database file.
        sql: SQL query to execute.
        timeout: Timeout in seconds.

    Returns:
        List of result tuples.

    Raises:
        sqlite3.Error: If the query fails.
    """
    conn = sqlite3.connect(db_path, timeout=timeout)
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        results = cursor.fetchall()
        return results
    finally:
        conn.close()


def get_table_names(db_path: str) -> list[str]:
    """Get all table names from a SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    return tables


def get_column_info(db_path: str, table_name: str) -> list[dict[str, Any]]:
    """Get column information for a table.

    Returns:
        List of dicts with keys: name, type, notnull, default, pk.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info('{table_name}');")
    columns = []
    for row in cursor.fetchall():
        columns.append({
            "cid": row[0],
            "name": row[1],
            "type": row[2],
            "notnull": bool(row[3]),
            "default": row[4],
            "pk": bool(row[5]),
        })
    conn.close()
    return columns


def get_sample_rows(db_path: str, table_name: str, limit: int = 3) -> list[tuple]:
    """Get sample rows from a table."""
    return execute_sql(db_path, f"SELECT * FROM '{table_name}' LIMIT {limit}")


def validate_database(db_path: str) -> bool:
    """Check if a SQLite database file is valid and accessible."""
    if not Path(db_path).exists():
        return False
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("SELECT 1;")
        conn.close()
        return True
    except sqlite3.Error:
        return False
