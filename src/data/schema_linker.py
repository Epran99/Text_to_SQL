"""
Schema-linking preprocessor.

Given a gold SQL query, identify referenced tables and build a *compact* schema
string containing only those tables (plus their FK partners). Optionally
augments columns with natural-language descriptions parsed from the BIRD
`database_description/*.csv` files.

Used at training time for SFT to:
  * Reduce prompt length (helps 2048-cap models like gpt-neo / phi-1.5 / pythia).
  * Teach the model to attend to the relevant subset of the schema.
  * Inject column descriptions which carry domain semantics that pure DDL lacks.

At evaluation time the full schema is still used (no oracle SQL available),
producing a slight train/eval mismatch but a net positive lift in practice.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Iterable

try:
    import sqlglot
    from sqlglot import exp
    _HAVE_SQLGLOT = True
except ImportError:
    _HAVE_SQLGLOT = False


# ---------- Table extraction from gold SQL ----------

_FALLBACK_TABLE_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+`?\"?([A-Za-z_][A-Za-z0-9_]*)`?\"?",
    flags=re.IGNORECASE,
)


def extract_referenced_tables(sql: str, known_tables: Iterable[str]) -> set[str]:
    """Return the set of `known_tables` referenced by `sql` (case-insensitive)."""
    known_lower = {t.lower(): t for t in known_tables}
    found: set[str] = set()

    if _HAVE_SQLGLOT:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
            if tree is not None:
                for tbl in tree.find_all(exp.Table):
                    name = tbl.name
                    if name and name.lower() in known_lower:
                        found.add(known_lower[name.lower()])
        except Exception:
            pass  # fall through to regex

    if not found:
        for m in _FALLBACK_TABLE_RE.finditer(sql):
            name = m.group(1)
            if name.lower() in known_lower:
                found.add(known_lower[name.lower()])

    return found


# ---------- Column descriptions ----------

def load_column_descriptions(db_dir: str | Path) -> dict[str, dict[str, str]]:
    """
    Parse `<db_dir>/database_description/*.csv` -> {table_lower: {col_lower: desc}}.

    BIRD CSVs have columns:
      original_column_name, column_name, column_description, data_format, value_description
    Some files use windows-1252 / latin-1 / mixed encodings.
    """
    desc_dir = Path(db_dir) / "database_description"
    if not desc_dir.is_dir():
        return {}
    out: dict[str, dict[str, str]] = {}
    for csv_path in desc_dir.glob("*.csv"):
        table_name = csv_path.stem.lower()
        col_map: dict[str, str] = {}
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                with open(csv_path, "r", encoding=enc, newline="") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        col = (row.get("original_column_name") or "").strip()
                        if not col:
                            continue
                        desc = (row.get("column_description") or "").strip()
                        val_desc = (row.get("value_description") or "").strip()
                        full = desc
                        if val_desc and val_desc.lower() != desc.lower():
                            full = (full + "; " if full else "") + f"values: {val_desc}"
                        if full:
                            col_map[col.lower()] = full[:160]  # cap to avoid prompt bloat
                break
            except (UnicodeDecodeError, csv.Error):
                continue
        if col_map:
            out[table_name] = col_map
    return out


# ---------- Compact schema rendering ----------

def _expand_with_fk_partners(
    keep: set[str], fk_pairs: list[tuple[str, str]]
) -> set[str]:
    """Add tables connected by a foreign key to any kept table (1 hop)."""
    expanded = set(keep)
    for a, b in fk_pairs:
        if a in keep or b in keep:
            expanded.add(a)
            expanded.add(b)
    return expanded


def build_compact_schema(
    db_path: str | Path,
    keep_tables: set[str] | None = None,
    descriptions: dict[str, dict[str, str]] | None = None,
    include_fk_partners: bool = True,
    max_chars: int = 6000,
) -> str:
    """
    Emit CREATE TABLE statements for `keep_tables` (plus 1-hop FK neighbours)
    using metadata from the SQLite file at `db_path`.

    If `keep_tables` is None or empty, returns the FULL schema (graceful
    fallback for parse failures).
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return ""
    descriptions = descriptions or {}

    # Read-only + immutable URI: no POSIX locking, safe for concurrent
    # reads on Ceph/NFS (where the default mode raises "locking protocol").
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    all_tables = [r[0] for r in cur.fetchall() if not r[0].startswith("sqlite_")]

    # Collect FK pairs first so we can do 1-hop expansion.
    fk_pairs: list[tuple[str, str]] = []
    for t in all_tables:
        try:
            cur.execute(f"PRAGMA foreign_key_list('{t}');")
            for fk in cur.fetchall():
                fk_pairs.append((t, fk[2]))
        except sqlite3.Error:
            continue

    if keep_tables:
        target = {t for t in keep_tables if t in all_tables}
        if include_fk_partners:
            target = _expand_with_fk_partners(target, fk_pairs)
        target &= set(all_tables)
        if not target:
            target = set(all_tables)  # fallback
    else:
        target = set(all_tables)

    parts: list[str] = []
    for table in all_tables:  # preserve original order
        if table not in target:
            continue
        cur.execute(f"PRAGMA table_info('{table}');")
        cols = cur.fetchall()
        col_descs = descriptions.get(table.lower(), {})
        col_strs: list[str] = []
        for col in cols:
            col_name = col[1]
            col_type = col[2] or "TEXT"
            line = f"{col_name} {col_type}"
            if col[5]:
                line += " PRIMARY KEY"
            desc = col_descs.get(col_name.lower())
            if desc:
                line += f"  -- {desc}"
            col_strs.append(line)
        cur.execute(f"PRAGMA foreign_key_list('{table}');")
        for fk in cur.fetchall():
            col_strs.append(f"FOREIGN KEY ({fk[3]}) REFERENCES {fk[2]}({fk[4]})")
        parts.append(f"CREATE TABLE {table} (\n  " + ",\n  ".join(col_strs) + "\n);")
    conn.close()

    schema = "\n\n".join(parts)
    if len(schema) > max_chars:
        schema = schema[:max_chars] + "\n-- (truncated)"
    return schema


# ---------- Convenience helpers ----------

def list_db_tables(db_path: str | Path) -> list[str]:
    db_path = Path(db_path)
    if not db_path.exists():
        return []
    # Read-only + immutable URI: no POSIX locking, safe for concurrent
    # reads on Ceph/NFS (where the default mode raises "locking protocol").
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    out = [r[0] for r in cur.fetchall() if not r[0].startswith("sqlite_")]
    conn.close()
    return out
