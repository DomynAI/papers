# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Memory-bounded Parquet access shared by the Stage-1 profilers.

Large tables (tens of millions of rows) must never be fully materialised in
Python. These helpers bound peak memory by what each profiler actually needs,
not by the table size:

- :func:`load_sample`: a deterministic reservoir sample, for the
  distribution-shaped profilers whose statistics are unbiased on a sample.
- :func:`load_columns`: a projected *full* read (only the named columns), for
  profilers that need the complete ordered sequence (e.g. temporal cadence,
  which row sampling would destroy).
- :func:`column_distinct`: exact distinct values of one column, for the
  containment/inclusion checks whose scores must stay exact. The distinct set
  is far smaller than the full column for key-like columns.

:func:`load_sample` and :func:`column_distinct` stream from disk via DuckDB.
Without DuckDB they fall back to a plain pyarrow read, which loses the memory
ceiling, and :func:`load_sample` then draws a different seeded sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    import duckdb

# DuckDB's REPEATABLE() sample seed is a signed integer; GlobalSeed.derive
# returns a full 64-bit value, so fold it into a safe positive range.
_SEED_MOD = 2_147_483_647


def _seed_for_duckdb(seed: int) -> int:
    return int(seed) % _SEED_MOD


def _connect() -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with the interactive progress bar disabled.

    The progress bar writes ANSI control codes to stdout, which would flood the
    background-task logs; profilers run headless so it is pure noise.
    """
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET enable_progress_bar=false")
    except Exception:
        pass
    return con


def parquet_row_count(path: str | Path) -> int:
    """Row count from Parquet footer metadata — no row data is read."""
    return pq.read_metadata(path).num_rows


def _quote(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'


def load_columns(path: str | Path, columns: list[str] | None = None) -> pa.Table:
    """Full read projected to ``columns`` (all columns when None).

    Projection alone bounds memory to the columns a profiler touches, without
    changing any statistic — used where the complete ordered sequence matters.
    """
    return pq.read_table(path, columns=list(columns) if columns else None)


def load_sample(
    path: str | Path,
    max_rows: int,
    seed: int,
    columns: list[str] | None = None,
) -> tuple[pa.Table, bool]:
    """Return ``(table, sampled)`` with at most ``max_rows`` rows.

    Tables at or below ``max_rows`` (or when ``max_rows <= 0``) are returned in
    full and ``sampled`` is False, byte-identical to a plain projected read.
    Larger tables are deterministically
    reservoir-sampled by DuckDB (REPEATABLE seed) and never materialise more
    than ``max_rows`` rows; ``sampled`` is True.
    """
    cols = list(columns) if columns else None
    n = parquet_row_count(path)
    if max_rows <= 0 or n <= max_rows:
        return load_columns(path, cols), False

    try:
        import duckdb  # noqa: F401  availability check; the connection comes from _connect()
    except ImportError:
        # Fallback: read full then down-sample with a seeded RNG (loses the
        # memory ceiling, but stays deterministic and correct).
        import numpy as np

        table = load_columns(path, cols)
        idx = np.sort(np.random.default_rng(seed).choice(table.num_rows, size=max_rows, replace=False))
        return table.take(pa.array(idx)), True

    con = _connect()
    try:
        esc = str(path).replace("'", "''")
        sel = ", ".join(_quote(c) for c in cols) if cols else "*"
        table = con.execute(
            f"SELECT {sel} FROM read_parquet('{esc}') "
            f"USING SAMPLE reservoir({int(max_rows)} ROWS) "
            f"REPEATABLE({_seed_for_duckdb(seed)})"
        ).fetch_arrow_table()
        return table, True
    finally:
        con.close()


def column_distinct(path: str | Path, column: str, *, drop_null: bool = True) -> pa.Array:
    """Exact distinct values of one column as a flat :class:`pa.Array`.

    Streams ``SELECT DISTINCT`` from disk via DuckDB so a 31M-row key column
    collapses to its (much smaller) distinct set without a full in-memory load.
    Matches the contract of ``table.column(c).drop_null().unique()``.
    """
    try:
        import duckdb  # noqa: F401  availability check; the connection comes from _connect()
    except ImportError:
        col = pq.read_table(path, columns=[column]).column(column)
        return col.drop_null().unique() if drop_null else col.unique()

    con = _connect()
    try:
        esc = str(path).replace("'", "''")
        q = f"SELECT DISTINCT {_quote(column)} AS v FROM read_parquet('{esc}')"
        if drop_null:
            q += f" WHERE {_quote(column)} IS NOT NULL"
        chunked = con.execute(q).fetch_arrow_table().column("v")
    finally:
        con.close()

    chunks = chunked.chunks
    if not chunks:
        return pa.array([], type=chunked.type)
    if len(chunks) == 1:
        return chunks[0]
    return pa.concat_arrays(chunks)
