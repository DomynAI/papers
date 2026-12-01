# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Detector 2: extreme statistical outliers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from verity_builder.masking.detectors.common import parse_float
from verity_builder.masking.ensemble import ColumnSignal


def detect_outliers(
    table_id: str,
    frame: pd.DataFrame,
    structural_columns: dict[str, dict[str, Any]],
) -> list[ColumnSignal]:
    """Flag numeric values far outside their column's distribution."""
    signals: list[ColumnSignal] = []
    row_count = len(frame)
    if row_count < 7:
        return signals

    for col_name in sorted(frame.columns):
        struct_col = structural_columns.get(col_name) or {}
        dist = (struct_col.get("distributional") or {}).get("numeric") or {}
        if not dist:
            continue
        p25 = dist.get("p25")
        p75 = dist.get("p75")
        if p25 is None or p75 is None:
            continue
        iqr = float(p75) - float(p25)
        if iqr <= 0:
            continue
        multiplier = 2.0 if dist.get("modality_test") != "unimodal" else 1.0
        soft_lower = float(p25) - 3.0 * multiplier * iqr
        soft_upper = float(p75) + 3.0 * multiplier * iqr
        hard_lower = float(p25) - 5.0 * multiplier * iqr
        hard_upper = float(p75) + 5.0 * multiplier * iqr

        # Classify each distinct value once, then broadcast with isin.
        series = frame[col_name]
        notna = series.notna()
        if not bool(notna.any()):
            continue
        hard_vals: list[Any] = []
        soft_vals: list[Any] = []
        for value in pd.unique(series[notna]):  # pyright: ignore[reportArgumentType, reportCallIssue]
            number = parse_float(value)
            if number is None:
                continue
            if number < hard_lower or number > hard_upper:
                hard_vals.append(value)
            elif number < soft_lower or number > soft_upper:
                soft_vals.append(value)

        hard_idx = series.index[notna & series.isin(hard_vals)].to_numpy() if hard_vals else np.empty(0, dtype=np.int64)  # pyright: ignore[reportAttributeAccessIssue]
        soft_idx = series.index[notna & series.isin(soft_vals)].to_numpy() if soft_vals else np.empty(0, dtype=np.int64)  # pyright: ignore[reportAttributeAccessIssue]
        if hard_idx.size or soft_idx.size:
            # Hard outliers are high confidence; soft are low. They are disjoint.
            signals.append(
                ColumnSignal(
                    column=col_name,
                    detector="outlier",
                    rows=np.concatenate([hard_idx, soft_idx]),
                    high_conf_rows=hard_idx,
                )
            )
    return signals
