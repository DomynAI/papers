# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Aggregate / table-level executors: uniqueness, cardinality, near-not-null.

These predicates cannot be evaluated row-by-row (``predicate_eval`` rejects
aggregates), so each is turned into a GROUP BY / COUNT query that also recovers
the offending rows where that is meaningful.
"""

from __future__ import annotations

import re

from verity_builder.execution.executors._common import (
    ExecContext,
    ExecOutcome,
    q,
    row_count,
    sample_rows,
    view_of,
    violating_row_ids,
)

# COUNT(*) = COUNT(DISTINCT col)  |  COUNT(*) = COUNT(DISTINCT (a, b))
_UNIQUE_COLS = re.compile(r"COUNT\(\s*DISTINCT\s*\(?([^)]+?)\)?\s*\)", re.IGNORECASE)
# COUNT(DISTINCT col) <= N
_CARD_N = re.compile(r"<=\s*([0-9]+)")
# ... / COUNT(*) < X
_NULL_THRESH = re.compile(r"<\s*([0-9]*\.?[0-9]+)")
_NULL_COL = re.compile(r"WHEN\s+(.+?)\s+IS\s+NULL", re.IGNORECASE)


def _columns(rule: dict, predicate: str, pattern: re.Pattern) -> list[str]:
    cols = [c for c in (rule.get("columns") or []) if c]
    if cols:
        return cols
    m = pattern.search(predicate)
    if not m:
        return []
    return [c.strip() for c in m.group(1).split(",") if c.strip()]


def run_uniqueness(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Check that the rule's columns hold no duplicate non-null key."""
    predicate = str(rule.get("formal_predicate") or "")
    cols = _columns(rule, predicate, _UNIQUE_COLS)
    if not cols:
        return ExecOutcome("uniqueness", "NOT_EXECUTABLE", message="Could not determine uniqueness columns.")
    view = view_of(ctx, table_id)
    keys = ", ".join(q(c) for c in cols)
    not_null = " AND ".join(f"{q(c)} IS NOT NULL" for c in cols)
    dup = f"SELECT {keys} FROM {view} WHERE {not_null} GROUP BY {keys} HAVING COUNT(*) > 1"
    sql = f"SELECT row_id FROM {view} WHERE ({keys}) IN ({dup})"
    try:
        row_ids = violating_row_ids(ctx, sql)
    except Exception as exc:
        return ExecOutcome("uniqueness", "ERROR", message=str(exc))
    n_rows = row_count(ctx, table_id)
    return ExecOutcome(
        "uniqueness",
        "FAIL" if row_ids else "PASS",
        n_rows_checked=n_rows,
        n_violations=len(row_ids),
        sample_violations=sample_rows(ctx, table_id, row_ids, cols),
        message="" if not row_ids else f"{len(row_ids)} rows share a duplicate key.",
        rendered_sql=sql,
    )


def run_cardinality(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Check that a column has no more distinct values than the rule's bound."""
    predicate = str(rule.get("formal_predicate") or "")
    cols = _columns(rule, predicate, _UNIQUE_COLS)
    m = _CARD_N.search(predicate)
    if not cols or not m:
        return ExecOutcome("cardinality", "NOT_EXECUTABLE", message="Could not parse cardinality bound.")
    bound = int(m.group(1))
    col = cols[0]
    view = view_of(ctx, table_id)
    cardinality_sql = f"SELECT COUNT(DISTINCT {q(col)}) FROM {view}"
    try:
        observed = int(ctx.conn.execute(cardinality_sql).fetchone()[0])  # pyright: ignore[reportOptionalSubscript]
    except Exception as exc:
        return ExecOutcome("cardinality", "ERROR", message=str(exc))
    n_rows = row_count(ctx, table_id)
    if observed <= bound:
        return ExecOutcome("cardinality", "PASS", n_rows_checked=n_rows, rendered_sql=cardinality_sql)
    return ExecOutcome(
        "cardinality",
        "FAIL",
        n_rows_checked=n_rows,
        n_violations=observed - bound,
        message=f"{col}: observed {observed} distinct values, allowed <= {bound}.",
        rendered_sql=cardinality_sql,
    )


def run_near_null(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Check that a column's null rate stays under the rule's threshold."""
    predicate = str(rule.get("formal_predicate") or "")
    cols = _columns(rule, predicate, _NULL_COL)
    m = _NULL_THRESH.search(predicate)
    if not cols or not m:
        return ExecOutcome("near_null", "NOT_EXECUTABLE", message="Could not parse null-rate threshold.")
    threshold = float(m.group(1))
    col = cols[0]
    view = view_of(ctx, table_id)
    n_rows = row_count(ctx, table_id)
    null_sql = f"SELECT row_id FROM {view} WHERE {q(col)} IS NULL"
    if n_rows == 0:
        return ExecOutcome("near_null", "PASS", n_rows_checked=0, rendered_sql=null_sql)
    try:
        n_null = int(ctx.conn.execute(f"SELECT COUNT(*) FROM {view} WHERE {q(col)} IS NULL").fetchone()[0])  # pyright: ignore[reportOptionalSubscript]
    except Exception as exc:
        return ExecOutcome("near_null", "ERROR", message=str(exc), rendered_sql=null_sql)
    rate = n_null / n_rows
    if rate < threshold:
        return ExecOutcome("near_null", "PASS", n_rows_checked=n_rows, rendered_sql=null_sql)
    row_ids = violating_row_ids(ctx, null_sql)
    return ExecOutcome(
        "near_null",
        "FAIL",
        n_rows_checked=n_rows,
        n_violations=n_null,
        sample_violations=sample_rows(ctx, table_id, row_ids, cols),
        message=f"{col}: null rate {rate:.4f} exceeds threshold {threshold}.",
        rendered_sql=null_sql,
    )
