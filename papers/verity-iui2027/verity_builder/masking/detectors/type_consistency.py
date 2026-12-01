# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Detector 1: type consistency checks."""

from __future__ import annotations

from typing import Any

import pandas as pd

from verity_builder.masking.detectors.common import (
    flag_rows_by_unique_value,
    get_pattern_checker,
    parse_float,
)
from verity_builder.masking.ensemble import ColumnSignal


def detect_type_consistency(
    table_id: str,
    frame: pd.DataFrame,
    structural_columns: dict[str, dict[str, Any]],
) -> list[ColumnSignal]:
    """Flag values whose type differs from the type of the rest of their column."""
    signals: list[ColumnSignal] = []
    for col_name in sorted(frame.columns):
        struct_col = structural_columns.get(col_name) or {}
        semantic_type = struct_col.get("inferred_semantic_type")
        if semantic_type is None:
            continue
        checker = get_pattern_checker(str(semantic_type))
        series = frame[col_name]

        if checker is not None:
            bad_rows = flag_rows_by_unique_value(series, lambda v: not checker(v))  # pyright: ignore[reportArgumentType, reportOptionalCall]
        elif semantic_type in {"numeric_measure", "signed_numeric", "probability_score"}:
            if semantic_type == "probability_score":

                def _bad(v: Any) -> bool:
                    number = parse_float(v)
                    return number is None or not (0.0 <= number <= 1.0)
            else:

                def _bad(v: Any) -> bool:
                    return parse_float(v) is None

            bad_rows = flag_rows_by_unique_value(series, _bad)  # pyright: ignore[reportArgumentType]
        else:
            continue

        rows = bad_rows.to_numpy()
        if rows.size:
            # type_consistency is always high confidence.
            signals.append(
                ColumnSignal(
                    column=col_name,
                    detector="type_consistency",
                    rows=rows,
                    high_conf_rows=rows,
                )
            )
    return signals
