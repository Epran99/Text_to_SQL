"""
Data preprocessor for Text-to-SQL tasks.
Handles schema linearization, question normalization, etc.
"""

import re
import sqlite3
from pathlib import Path
from typing import Any

from loguru import logger


class SchemaLinearizer:
    """Converts database schemas into text representations for prompts."""

    def linearize_from_sqlite(self, db_path: str) -> str:
        """Extract and linearize schema from a SQLite database file.

        Args:
            db_path: Path to the SQLite database.

        Returns:
            Linearized schema string.
        """
        if not Path(db_path).exists():
            logger.warning(f"Database file not found: {db_path}")
            return ""

        # Open read-only + immutable: disables POSIX locking and journal/WAL
        # creation. Required for concurrent reads on Ceph/NFS where SQLite's
        # advisory locks don't work reliably ("locking protocol" errors).
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        cursor = conn.cursor()

        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]

        schema_parts = []
        for table in tables:
            cursor.execute(f"PRAGMA table_info('{table}');")
            columns = cursor.fetchall()

            col_strs = []
            for col in columns:
                col_name = col[1]
                col_type = col[2] or "TEXT"
                is_pk = col[5]
                col_str = f"{col_name} {col_type}"
                if is_pk:
                    col_str += " PRIMARY KEY"
                col_strs.append(col_str)

            # Get foreign keys
            cursor.execute(f"PRAGMA foreign_key_list('{table}');")
            fks = cursor.fetchall()
            for fk in fks:
                col_strs.append(
                    f"FOREIGN KEY ({fk[3]}) REFERENCES {fk[2]}({fk[4]})"
                )

            schema_parts.append(
                f"CREATE TABLE {table} (\n  " + ",\n  ".join(col_strs) + "\n);"
            )

        conn.close()
        return "\n\n".join(schema_parts)

    def linearize_compact(self, db_path: str) -> str:
        """Create a compact schema representation (table: col1, col2, ...).

        Args:
            db_path: Path to the SQLite database.

        Returns:
            Compact schema string.
        """
        if not Path(db_path).exists():
            return ""

        # Open read-only + immutable: disables POSIX locking and journal/WAL
        # creation. Required for concurrent reads on Ceph/NFS where SQLite's
        # advisory locks don't work reliably ("locking protocol" errors).
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        cursor = conn.cursor()

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]

        parts = []
        for table in tables:
            cursor.execute(f"PRAGMA table_info('{table}');")
            columns = [col[1] for col in cursor.fetchall()]
            parts.append(f"{table}: {', '.join(columns)}")

        conn.close()
        return "\n".join(parts)


class QuestionNormalizer:
    """Normalizes natural language questions."""

    @staticmethod
    def normalize(question: str) -> str:
        """Basic normalization of a question string."""
        # Lowercase
        q = question.strip()
        # Normalize whitespace
        q = re.sub(r"\s+", " ", q)
        # Ensure question mark
        if q and not q.endswith("?"):
            q += "?"
        return q


class DataPreprocessor:
    """Main preprocessor combining schema linearization and question normalization."""

    def __init__(self):
        self.schema_linearizer = SchemaLinearizer()
        self.question_normalizer = QuestionNormalizer()

    def prepare_example(
        self, example: dict[str, Any], db_base_path: str, schema_format: str = "create"
    ) -> dict[str, Any]:
        """Prepare a single example for model input.

        Args:
            example: Raw example dict from loader.
            db_base_path: Base path to database files.
            schema_format: 'create' for CREATE TABLE or 'compact' for table: cols.

        Returns:
            Processed example with schema and normalized question.
        """
        db_id = example.get("db_id", example.get("table_id", ""))
        db_path = str(Path(db_base_path) / db_id / f"{db_id}.sqlite")

        if schema_format == "create":
            schema = self.schema_linearizer.linearize_from_sqlite(db_path)
        else:
            schema = self.schema_linearizer.linearize_compact(db_path)

        return {
            **example,
            "schema": schema,
            "normalized_question": self.question_normalizer.normalize(
                example.get("question", "")
            ),
        }
