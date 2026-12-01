# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Detector 3: format and pattern validation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from verity_builder.masking.detectors.common import (
    flag_rows_by_unique_value,
    get_pattern_checker,
)
from verity_builder.masking.ensemble import ColumnSignal

_CANONICAL_PATTERN_TYPES = {
    "email",
    "url",
    "uuid",
    "date",
    "datetime",
    "timestamp",
    "currency_code",
    "country_code",
    "postal_code",
    "phone",
    "latitude",
    "longitude",
    "integer_string",
    "decimal_string",
}


def detect_format_patterns(
    table_id: str,
    frame: pd.DataFrame,
    structural_columns: dict[str, dict[str, Any]],
) -> list[ColumnSignal]:
    """Flag values that do not match the format of their column's semantic type."""
    signals: list[ColumnSignal] = []
    for col_name in sorted(frame.columns):
        struct_col = structural_columns.get(col_name) or {}
        semantic_type = str(struct_col.get("inferred_semantic_type") or "")
        if semantic_type not in _CANONICAL_PATTERN_TYPES:
            continue
        checker = get_pattern_checker(semantic_type)
        if checker is None:
            continue
        bad_rows = flag_rows_by_unique_value(frame[col_name], lambda v: not checker(v))  # pyright: ignore[reportArgumentType, reportOptionalCall]
        rows = bad_rows.to_numpy()
        if rows.size:
            # format_pattern is always low confidence (no high_conf_rows).
            signals.append(ColumnSignal(column=col_name, detector="format_pattern", rows=rows))
    return signals
