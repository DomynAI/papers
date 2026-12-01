# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Table loading + row_id materialisation for rule execution.

The canonical tables at ``runs/<run_id>/00_tables/<table_id>.parquet`` do **not**
carry a ``row_id`` column. The executors key violations on ``row_id``, so before
evaluating we copy each table into a scratch dir with a positional ``row_id``
prepended (``range(len(df))``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROW_ID = "row_id"
TABLES_SUBDIR = "00_tables"
INGEST_REPORT = "00_ingest_report.json"


def load_run_tables(run_dir: Path) -> dict[str, Path]:
    """Return ``{table_id: parquet_path}`` for the run's canonical tables."""
    tables_dir = run_dir / TABLES_SUBDIR
    if not tables_dir.exists():
        return {}
    return {p.stem: p for p in sorted(tables_dir.glob("*.parquet"))}


def load_ingest_maps(run_dir: Path) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Build ``(name_to_id, id_to_name, known_tables)`` from the ingest report.

    ``known_tables`` is the union of table ids and names — passed to the
    predicate evaluator so references to either form are accepted.
    """
    name_to_id: dict[str, str] = {}
    id_to_name: dict[str, str] = {}
    report_path = run_dir / INGEST_REPORT
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text())
            for t in report.get("tables", []):
                tid, tname = t.get("table_id"), t.get("table_name")
                if tid and tname:
                    name_to_id[tname] = tid
                    id_to_name[tid] = tname
        except Exception:
            pass
    known = set(name_to_id) | set(id_to_name) | set(load_run_tables(run_dir))
    return name_to_id, id_to_name, known


def materialize_with_row_id(run_dir: Path, work_dir: Path) -> dict[str, Path]:
    """Copy each canonical table into *work_dir* with a positional ``row_id``.

    Returns ``{table_id: augmented_parquet_path}``. Idempotent: a table that
    already has a ``row_id`` column is copied through unchanged.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for tid, src in load_run_tables(run_dir).items():
        df = pd.read_parquet(src)
        if ROW_ID not in df.columns:
            df.insert(0, ROW_ID, range(len(df)))
        dst = work_dir / f"{tid}.parquet"
        df.to_parquet(dst, index=False)
        out[tid] = dst
    return out


def resolve_table_id(
    rule_table: str,
    paths: dict[str, Path],
    name_to_id: dict[str, str],
) -> str | None:
    """Resolve a rule's ``table`` field (id or name) to a present table_id."""
    if not rule_table:
        return next(iter(paths), None) if len(paths) == 1 else None
    if rule_table in paths:
        return rule_table
    mapped = name_to_id.get(rule_table)
    if mapped and mapped in paths:
        return mapped
    # last resort: single-table runs always resolve to the one table
    if len(paths) == 1:
        return next(iter(paths))
    return None
