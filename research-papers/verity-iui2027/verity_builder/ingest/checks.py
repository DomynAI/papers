# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Ingest checks on table size and duplicate rows. The other ingest checks run in loader.py."""

from __future__ import annotations

from typing import Literal

import pandas as pd


def check_min_size(row_count: int, column_count: int) -> bool:
    """Return True if the table has at least 5 rows and 2 columns."""
    return row_count >= 5 and column_count >= 2


def check_max_size_mode(row_count: int) -> Literal["in_memory", "duckdb", "spark"]:
    """Return the profiling mode: DuckDB above 10M rows, otherwise in memory. "spark" is reserved and unused."""
    if row_count > 10_000_000:
        return "duckdb"
    return "in_memory"


def count_duplicate_rows(df: pd.DataFrame) -> float:
    """Return the fraction of rows that are exact full-row duplicates. The rows are kept."""
    if len(df) == 0:
        return 0.0
    return float(df.duplicated().sum()) / len(df)
