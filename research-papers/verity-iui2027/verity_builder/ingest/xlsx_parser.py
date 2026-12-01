# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Smart XLSX sheet parser.

Handles two real-world patterns that break the naive ``pd.read_excel`` call:

1. **Merged / multi-row header blocks** — title rows, company names, or report
   metadata that span multiple rows above the actual column headers, causing
   pandas to produce "Unnamed: N" column names.

2. **Multiple tables per sheet** — two or more rectangular data blocks within a
   single worksheet, each with their own header row, separated by one or more
   fully-empty rows.

Public entry point::

    from verity_builder.ingest.xlsx_parser import parse_xlsx_sheet
    results = parse_xlsx_sheet(raw_bytes, sheet_name)
    # → list of (sub_table_name, dataframe, parse_warnings)
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd


def _is_empty(v: Any) -> bool:
    """True for None, NaN / NaT, and blank / whitespace-only strings."""
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    try:
        if pd.isna(v):
            return True
    except Exception:
        pass
    if isinstance(v, str) and not v.strip():
        return True
    return False


def _header_score(row: pd.Series) -> float:
    """Score how likely this row is a column-header row (0 → 1).

    High score: many distinct, non-empty **string** values → real column names.
    Low score:  all empty; a single merged-cell title; or all numeric/date.

    The product of three rates — fill x string x distinct — means a single
    failing dimension collapses the score, which avoids false positives.
    """
    n_cols = max(len(row), 1)
    non_empty = [v for v in row if not _is_empty(v)]
    if len(non_empty) < 2:
        return 0.0

    fill_rate = len(non_empty) / n_cols

    # Genuine column names are strings; numeric / date cells more often data.
    string_vals = [v for v in non_empty if isinstance(v, str) and v.strip()]
    string_rate = len(string_vals) / len(non_empty)

    # A merged-cell title repeats one value; real headers are distinct.
    distinct_rate = len({str(v) for v in non_empty}) / len(non_empty)

    return fill_rate * string_rate * distinct_rate


def _is_row_empty(row: pd.Series) -> bool:
    return all(_is_empty(v) for v in row)


@dataclass
class _Region:
    header_row: int  # 0-based index into the raw (header=None) DataFrame
    data_start: int  # first data row index (header_row + 1 unless blank rows intervene)
    data_end: int  # exclusive end index (slice end)
    scan_start: int  # first non-empty row of this table's scan window (after the gap)


# Maximum number of rows to scan when searching for a header candidate.
_MAX_HEADER_SCAN = 25
# Minimum header-score to accept a row as the column-header row.
_HEADER_SCORE_MIN = 0.15
# Consecutive fully-empty rows required to mark a table boundary.
_GAP_ROWS = 2


def _find_next_region(raw_df: pd.DataFrame, start: int) -> _Region | None:
    """Detect the next table region at or after *start*.

    Returns ``None`` when no further table is found.
    """
    n_rows = len(raw_df)

    # Skip leading empty rows (inter-table gap).
    while start < n_rows and _is_row_empty(raw_df.iloc[start]):
        start += 1
    if start >= n_rows:
        return None
    scan_start = start

    # Take the highest-scoring row in the scan window as the header. Stop at an
    # empty row so the scan cannot cross into the next table's block.
    scan_end = min(start + _MAX_HEADER_SCAN, n_rows)
    best_score = 0.0
    best_row: int | None = None

    for i in range(start, scan_end):
        if _is_row_empty(raw_df.iloc[i]):
            break
        score = _header_score(raw_df.iloc[i])
        if score > best_score:
            best_score = score
            best_row = i

    if best_row is None or best_score < _HEADER_SCORE_MIN:
        # No convincing header found; treat the first non-empty row as the
        # header as a best-effort fallback.
        best_row = start

    data_start = best_row + 1
    # Skip any blank rows immediately below the header (some reports insert a
    # blank line between the header and the first data row).
    while data_start < n_rows and _is_row_empty(raw_df.iloc[data_start]):
        data_start += 1

    if data_start >= n_rows:
        return None  # header with no data rows

    # Find where data ends (gap or sheet end)
    data_end = n_rows
    consecutive_empty = 0
    for i in range(data_start, n_rows):
        if _is_row_empty(raw_df.iloc[i]):
            consecutive_empty += 1
            if consecutive_empty >= _GAP_ROWS:
                data_end = i - consecutive_empty + 1
                break
        else:
            consecutive_empty = 0

    if data_end <= data_start:
        return None

    return _Region(header_row=best_row, data_start=data_start, data_end=data_end, scan_start=scan_start)


def _find_all_regions(raw_df: pd.DataFrame) -> list[_Region]:
    """Detect all table regions in one sheet."""
    regions: list[_Region] = []
    cursor = 0
    while cursor < len(raw_df):
        region = _find_next_region(raw_df, cursor)
        if region is None:
            break
        regions.append(region)
        cursor = region.data_end  # advance past this region; gap rows skipped by _find_next_region
    return regions


def _region_to_df(raw_df: pd.DataFrame, region: _Region) -> pd.DataFrame:
    """Build a clean DataFrame from a detected region.

    Column names are taken from the header row; empty header cells get
    "Unnamed: N" names (same convention pandas uses) so ``normalise_columns``
    downstream can handle them uniformly.
    """
    header_vals = list(raw_df.iloc[region.header_row])
    data_slice = raw_df.iloc[region.data_start : region.data_end].copy()

    def _col_name(v: Any, idx: int) -> str:
        if _is_empty(v):
            return f"Unnamed: {idx}"
        s = str(v).strip()
        return s if s else f"Unnamed: {idx}"

    col_names = [_col_name(v, i) for i, v in enumerate(header_vals)]
    data_slice.columns = pd.Index(col_names)
    data_slice = data_slice.reset_index(drop=True)

    # Drop fully-empty columns (e.g. gap columns between side-by-side mini-tables).
    non_empty_cols = [c for c in data_slice.columns if not data_slice[c].isna().all()]
    if non_empty_cols:
        data_slice = data_slice[non_empty_cols]

    # Drop fully-empty rows (trailing blank lines within the region).
    data_slice = data_slice.dropna(how="all").reset_index(drop=True)

    return data_slice


def parse_xlsx_sheet(
    raw_bytes: bytes,
    sheet_name: str,
) -> list[tuple[str, pd.DataFrame, list[str]]]:
    """Parse one XLSX sheet into one or more DataFrames.

    Detects and skips merged-cell header/metadata rows above the actual column
    headers, and splits a sheet that contains multiple tables (separated by
    empty rows) into separate DataFrames.

    Returns:
    -------
    list of ``(sub_table_name, dataframe, parse_warnings)``

    * Single table → ``[(sheet_name, df, warnings)]``
    * Multiple tables → ``[(sheet_name + "_1", df1, w1), (sheet_name + "_2", df2, w2), …]``
    """
    warnings: list[str] = []

    # Read with header=None so we can inspect the raw layout; pandas infers
    # cell types normally (so numeric/date data columns keep their types).
    try:
        raw_df = pd.read_excel(
            io.BytesIO(raw_bytes),
            sheet_name=sheet_name,
            header=None,
        )
    except Exception as exc:
        warnings.append(f"Raw-read failed ({exc}); falling back to default header=0 read.")
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name)
            return [(sheet_name, df, warnings)]
        except Exception as exc2:
            raise ValueError(f"Could not read sheet '{sheet_name}': {exc2}") from exc2

    if raw_df.empty:
        return [(sheet_name, pd.DataFrame(), warnings)]

    regions = _find_all_regions(raw_df)

    if not regions:
        warnings.append(f"Sheet '{sheet_name}': no table structure detected; using default header=0 read.")
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name)
        except Exception:
            df = raw_df
        return [(sheet_name, df, warnings)]

    if len(regions) > 1:
        warnings.append(
            f"Sheet '{sheet_name}': found {len(regions)} tables "
            f"(separated by {_GAP_ROWS}+ empty rows) — "
            "each is ingested as a separate table."
        )

    results: list[tuple[str, pd.DataFrame, list[str]]] = []
    for i, region in enumerate(regions):
        df = _region_to_df(raw_df, region)
        if df.empty or len(df.columns) < 1:
            continue

        name = sheet_name if len(regions) == 1 else f"{sheet_name}_{i + 1}"

        region_warnings = list(warnings)
        skipped_meta = region.header_row - region.scan_start
        if skipped_meta > 0:
            region_warnings.append(
                f"Skipped {skipped_meta} row(s) of header/metadata before "
                f"column names (header at sheet row {region.header_row + 1})."
            )

        results.append((name, df, region_warnings))

    if not results:
        warnings.append(f"Sheet '{sheet_name}': all detected regions are empty; using default header=0 read.")
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name)
        except Exception:
            df = raw_df
        return [(sheet_name, df, warnings)]

    return results
