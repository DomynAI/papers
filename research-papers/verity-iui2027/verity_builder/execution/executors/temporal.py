# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Temporal-macro executors: MONOTONIC, CALENDAR_ALIGNED, TEMPORAL_FREQUENCY.

These are custom DSL macros (not SQL), evaluated with pandas over the target
table in ``row_id`` order. TEMPORAL_FREQUENCY has no unambiguous deterministic
semantics here, so it is reported NOT_EXECUTABLE rather than guessed.
"""

from __future__ import annotations

import re

import pandas as pd

from verity_builder.execution.executors._common import (
    ExecContext,
    ExecOutcome,
    sample_rows,
)

_MACRO = re.compile(
    r"\b(MONOTONIC|CALENDAR_ALIGNED|TEMPORAL_FREQUENCY)\s*\(\s*(.+?)\s*(?:,\s*'(.+?)')?\s*\)", re.IGNORECASE
)


def _target_df(rule: dict, table_id: str, ctx: ExecContext) -> pd.DataFrame:
    df = pd.read_parquet(ctx.paths[table_id])
    return df.sort_values("row_id").reset_index(drop=True)


def run(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Evaluate a temporal macro (MONOTONIC or CALENDAR_ALIGNED) on one column."""
    predicate = str(rule.get("formal_predicate") or "")
    m = _MACRO.search(predicate)
    if not m:
        return ExecOutcome("temporal_macro", "NOT_EXECUTABLE", message="Could not parse temporal macro.")
    macro = m.group(1).upper()
    col = (m.group(2) or "").strip()
    arg = (m.group(3) or "").strip()
    cols = list(rule.get("columns") or []) or [col]
    col = cols[0] if cols else col

    df = _target_df(rule, table_id, ctx)
    if col not in df.columns:
        return ExecOutcome("temporal_macro", "NOT_EXECUTABLE", message=f"Column '{col}' not in table.")
    n_rows = len(df)

    if macro == "MONOTONIC":
        return _monotonic(df, col, arg or "non_decreasing", cols, table_id, ctx, n_rows)
    if macro == "CALENDAR_ALIGNED":
        return _calendar_aligned(df, col, arg or "business_days", cols, table_id, ctx, n_rows)
    # TEMPORAL_FREQUENCY — cadence semantics are dataset-specific; don't guess.
    return ExecOutcome(
        "temporal_macro",
        "NOT_EXECUTABLE",
        n_rows_checked=n_rows,
        message="TEMPORAL_FREQUENCY has no deterministic executable semantics yet.",
    )


def _monotonic(
    df: pd.DataFrame, col: str, direction: str, cols: list[str], table_id: str, ctx: ExecContext, n_rows: int
) -> ExecOutcome:
    s = df[col]
    prev = s.shift(1)
    if direction.startswith("non_dec") or direction in {"increasing", "asc"}:
        bad = s < prev
    elif direction.startswith("non_inc") or direction in {"decreasing", "desc"}:
        bad = s > prev
    else:
        return ExecOutcome("temporal_macro", "NOT_EXECUTABLE", message=f"Unknown MONOTONIC direction '{direction}'.")
    bad = bad.fillna(False)
    row_ids = df.loc[bad, "row_id"].astype(int).tolist()
    return ExecOutcome(
        "temporal_macro",
        "FAIL" if row_ids else "PASS",
        n_rows_checked=n_rows,
        n_violations=len(row_ids),
        sample_violations=sample_rows(ctx, table_id, row_ids, cols),
        message="" if not row_ids else f"{col} breaks {direction} order at {len(row_ids)} rows.",
    )


def _calendar_aligned(
    df: pd.DataFrame, col: str, kind: str, cols: list[str], table_id: str, ctx: ExecContext, n_rows: int
) -> ExecOutcome:
    dt = pd.to_datetime(df[col], errors="coerce")
    if kind == "business_days":
        # weekday(): Mon=0 … Sun=6; 5,6 are the weekend.
        bad = dt.dt.weekday >= 5
    else:
        return ExecOutcome("temporal_macro", "NOT_EXECUTABLE", message=f"Unsupported CALENDAR_ALIGNED kind '{kind}'.")
    bad = bad.fillna(False)
    row_ids = df.loc[bad, "row_id"].astype(int).tolist()
    return ExecOutcome(
        "temporal_macro",
        "FAIL" if row_ids else "PASS",
        n_rows_checked=n_rows,
        n_violations=len(row_ids),
        sample_violations=sample_rows(ctx, table_id, row_ids, cols),
        message="" if not row_ids else f"{col}: {len(row_ids)} rows fall outside {kind}.",
    )
