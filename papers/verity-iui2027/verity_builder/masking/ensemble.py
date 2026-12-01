# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Ensemble aggregation for Stage 2 pre-existing issue masking."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_EMPTY_ROWS = np.empty(0, dtype=np.int64)


@dataclass(frozen=True)
class ColumnSignal:
    """One detector's verdict for one column, as row-index arrays.

    ``rows`` holds the flagged row positions (0-based, matching the reset frame
    index); ``high_conf_rows`` is the subset flagged with high confidence (always
    ⊆ ``rows``). Whole row arrays, not one object per cell, keep a table of
    millions of rows from materialising millions of per-cell flag objects. Row
    indices need not be unique across signals of the same detector (e.g. one
    signal per functional dependency): the ensemble dedupes per detector for vote
    counting, while the per-emission totals feed the detector breakdown.
    """

    column: str
    detector: str
    rows: np.ndarray = field(default_factory=lambda: _EMPTY_ROWS)
    high_conf_rows: np.ndarray = field(default_factory=lambda: _EMPTY_ROWS)


@dataclass
class TableEnsembleResult:
    """Cells flagged for one table after combining the detectors, with the agreement counts."""

    cells_flagged: dict[str, dict[str, Any]]
    final_mask: np.ndarray
    row_mask: np.ndarray
    agreement_distribution: dict[str, int]
    detector_breakdown: dict[str, dict[str, int | float]]


def _empty_cell_entry() -> dict[str, Any]:
    return {
        "row_ids": [],
        "per_row_votes": {},
        "per_row_high_confidence": {},
        "per_row_detectors": {},
        "per_row_high_confidence_detectors": {},
    }


def aggregate_table_flags(
    *,
    table_id: str,
    column_names: list[str],
    frame: pd.DataFrame,
    signals: list[ColumnSignal],
) -> TableEnsembleResult:
    """Aggregate per-column detector signals into the final cell/row mask.

    Streams one column at a time so peak memory is bounded by the mandatory
    ``final_mask`` (the rowsxcols boolean artifact written to parquet) plus a
    handful of length-``row_count`` vectors — never several dense rowsxcols
    arrays at once. Null-cell filtering uses each column's own ``notna`` rather
    than a pre-materialised full-frame mask.
    """
    column_to_index = {name: idx for idx, name in enumerate(column_names)}
    n_cols = len(column_names)
    row_count = len(frame)

    # Bucket raw signals by column → detector (rows not yet null-filtered; that
    # is done per column below, against that column's own notna vector).
    by_col: dict[int, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = defaultdict(lambda: defaultdict(list))
    for sig in signals:
        col_idx = column_to_index.get(sig.column)
        if col_idx is None:
            continue
        by_col[col_idx][sig.detector].append((sig.rows, sig.high_conf_rows))

    final_mask = np.zeros((row_count, n_cols), dtype=bool)  # the only dense output
    flagged_counts = np.zeros(row_count, dtype=np.int32)
    non_null_counts = np.zeros(row_count, dtype=np.int32)
    detector_breakdown: dict[str, dict[str, int | float]] = defaultdict(
        lambda: {"flag_count": 0, "high_confidence_count": 0}
    )
    # votes_v counts (v = 1..5) accumulated across columns; votes_0 derived last.
    agreement = dict.fromkeys(range(1, 6), 0)
    cells_flagged: dict[str, dict[str, Any]] = {}

    for col_idx, col_name in enumerate(column_names):
        nn_col = frame[col_name].notna().to_numpy()
        non_null_counts += nn_col
        det_map = by_col.get(col_idx)
        if not det_map:
            cells_flagged[col_name] = _empty_cell_entry()
            continue

        votes_col = np.zeros(row_count, dtype=np.int16)
        high_conf_col = np.zeros(row_count, dtype=bool)
        det_unique: dict[str, np.ndarray] = {}
        hc_unique: dict[str, np.ndarray] = {}

        for detector, pairs in det_map.items():
            rows_list: list[np.ndarray] = []
            hc_list: list[np.ndarray] = []
            for rows, hc in pairs:
                if rows.size:
                    rows = rows[nn_col[rows]]
                if hc.size:
                    hc = hc[nn_col[hc]]
                if rows.size == 0:
                    continue
                rows_list.append(rows)
                if hc.size:
                    hc_list.append(hc)
                detector_breakdown[detector]["flag_count"] += int(rows.size)
                detector_breakdown[detector]["high_confidence_count"] += int(hc.size)
            unique = np.unique(np.concatenate(rows_list)) if rows_list else _EMPTY_ROWS
            det_unique[detector] = unique
            if unique.size:
                votes_col[unique] += 1
            hc_u = np.unique(np.concatenate(hc_list)) if hc_list else _EMPTY_ROWS
            hc_unique[detector] = hc_u
            if hc_u.size:
                high_conf_col[hc_u] = True

        for vote_count in range(1, 6):
            agreement[vote_count] += int(np.count_nonzero(votes_col == vote_count))

        suspect_col = ((votes_col >= 2) | high_conf_col) & nn_col
        final_mask[:, col_idx] = suspect_col
        flagged_counts += suspect_col

        row_ids = np.flatnonzero(suspect_col)
        row_id_list = row_ids.tolist()
        per_row_detectors: dict[str, list[str]] = {str(r): [] for r in row_id_list}
        per_row_hc_detectors: dict[str, list[str]] = {str(r): [] for r in row_id_list}
        for detector, det_rows in det_unique.items():
            if det_rows.size == 0:
                continue
            for row_id in det_rows[np.isin(det_rows, row_ids, assume_unique=True)].tolist():
                per_row_detectors[str(row_id)].append(detector)
        for detector, det_rows in hc_unique.items():
            if det_rows.size == 0:
                continue
            for row_id in det_rows[np.isin(det_rows, row_ids, assume_unique=True)].tolist():
                per_row_hc_detectors[str(row_id)].append(detector)
        cells_flagged[col_name] = {
            "row_ids": row_id_list,
            "per_row_votes": {str(r): int(votes_col[r]) for r in row_id_list},
            "per_row_high_confidence": {str(r): bool(high_conf_col[r]) for r in row_id_list},
            "per_row_detectors": {k: sorted(v) for k, v in per_row_detectors.items()},
            "per_row_high_confidence_detectors": {k: sorted(v) for k, v in per_row_hc_detectors.items()},
        }

    with np.errstate(divide="ignore", invalid="ignore"):
        flagged_fraction = np.divide(
            flagged_counts,
            non_null_counts,
            out=np.zeros(row_count, dtype=float),
            where=non_null_counts > 0,
        )
    row_mask = flagged_fraction > 0.3
    final_mask[row_mask, :] = True

    total_cells = max(row_count * max(n_cols, 1), 1)
    agreement_distribution = {f"votes_{v}": int(agreement[v]) for v in range(1, 6)}
    agreement_distribution["votes_0"] = total_cells - sum(agreement.values())
    for stats in detector_breakdown.values():
        stats["dataset_rate"] = float(stats["flag_count"]) / total_cells

    return TableEnsembleResult(
        cells_flagged=cells_flagged,
        final_mask=final_mask,
        row_mask=row_mask,
        agreement_distribution=agreement_distribution,
        detector_breakdown=dict(sorted(detector_breakdown.items())),
    )
