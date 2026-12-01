# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Shared context, outcome type, and SQL helpers for executors."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb


@dataclass
class ExecContext:
    """Shared state for one execution run, passed to every executor."""

    conn: duckdb.DuckDBPyConnection
    paths: dict[str, Path]  # table_id -> row_id-augmented parquet
    name_to_id: dict[str, str]
    id_to_name: dict[str, str]
    known_tables: set[str]
    views: dict[str, str]  # table_id -> registered duckdb view name
    sample_n: int = 20


@dataclass
class ExecOutcome:
    """What an executor returns; the engine wraps it into a RuleVerdict."""

    executor: str
    status: str  # PASS | FAIL | NOT_EXECUTABLE | ERROR
    n_rows_checked: int = 0
    n_violations: int = 0
    sample_violations: list[dict] = field(default_factory=list)
    message: str = ""
    rendered_sql: str = ""


def q(ident: str) -> str:
    """Quote a SQL identifier safely (doubles embedded quotes)."""
    return '"' + str(ident).replace('"', '""') + '"'


def view_of(ctx: ExecContext, table_id: str) -> str:
    """Return the registered view name for *table_id* (falls back to quoted id)."""
    return ctx.views.get(table_id, q(table_id))


def row_count(ctx: ExecContext, table_id: str) -> int:
    view = view_of(ctx, table_id)
    return int(ctx.conn.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0])  # pyright: ignore[reportOptionalSubscript]


def sample_rows(
    ctx: ExecContext,
    table_id: str,
    row_ids: list[int],
    columns: list[str],
) -> list[dict[str, Any]]:
    """Fetch up to ``ctx.sample_n`` offending rows, projecting ``columns``."""
    if not row_ids:
        return []
    view = view_of(ctx, table_id)
    ids = row_ids[: ctx.sample_n]
    # Project row_id + the rule's columns that actually exist in the table.
    existing = _existing_columns(ctx, table_id)
    proj_cols = [c for c in columns if c in existing]
    select = ", ".join(["row_id", *[q(c) for c in proj_cols]]) if proj_cols else "row_id"
    placeholders = ", ".join(str(int(r)) for r in ids)
    try:
        df = ctx.conn.execute(
            f"SELECT {select} FROM {view} WHERE row_id IN ({placeholders}) ORDER BY row_id LIMIT {int(ctx.sample_n)}"
        ).fetchdf()
        return df.to_dict("records")
    except Exception:
        return [{"row_id": int(r)} for r in ids]


def _existing_columns(ctx: ExecContext, table_id: str) -> set[str]:
    view = view_of(ctx, table_id)
    try:
        cols = ctx.conn.execute(f"SELECT * FROM {view} LIMIT 0").fetchdf().columns
        return set(cols)
    except Exception:
        return set()


def violating_row_ids(ctx: ExecContext, sql: str) -> list[int]:
    """Run a query expected to return a single ``row_id`` column."""
    rows = ctx.conn.execute(sql).fetchall()
    return [int(r[0]) for r in rows]
