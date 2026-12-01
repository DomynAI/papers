# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Detector 5: lexical anomalies in low-cardinality categoricals."""

from __future__ import annotations

from typing import Any

import pandas as pd

from verity_builder.masking.detectors.common import edit_distance, normalize_text
from verity_builder.masking.ensemble import ColumnSignal


def detect_lexical_anomalies(
    table_id: str,
    frame: pd.DataFrame,
    structural_columns: dict[str, dict[str, Any]],
) -> list[ColumnSignal]:
    """Flag rare categorical values that are a small edit away from a frequent value, such as typos."""
    signals: list[ColumnSignal] = []
    row_count = len(frame)
    for col_name in sorted(frame.columns):
        struct_col = structural_columns.get(col_name) or {}
        if struct_col.get("inferred_semantic_type") != "low_cardinality_categorical":
            continue
        categorical = (struct_col.get("distributional") or {}).get("categorical") or {}
        top_k = [
            normalize_text(item.get("value")) for item in categorical.get("top_k", []) if item.get("value") is not None
        ]
        if not top_k:
            continue
        raw = frame[col_name]
        notna = raw.notna()
        if not bool(notna.any()):
            continue
        # Normalise once per distinct raw value, then broadcast.
        norm_of_raw = {rv: normalize_text(rv) for rv in pd.unique(raw[notna])}  # pyright: ignore[reportArgumentType, reportCallIssue]
        counts = raw[notna].map(norm_of_raw).value_counts(dropna=False)  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
        rare_limit = max(int(row_count * 0.005), 2)

        # Decide flag + confidence once per distinct normalised value. Edit
        # distance (the expensive bit) is therefore computed per value, not row.
        decision: dict[str, bool] = {}
        for normalized, count in counts.items():
            if not normalized:
                continue
            if int(count) >= rare_limit:
                continue
            nearest_distance = min(edit_distance(normalized, vocab) for vocab in top_k)  # pyright: ignore[reportArgumentType]
            high_confidence = int(count) == 1 and nearest_distance <= 2
            if nearest_distance >= 3 or high_confidence:
                decision[normalized] = high_confidence  # pyright: ignore[reportArgumentType]

        if not decision:
            continue
        norm_full = raw.map(norm_of_raw)  # pyright: ignore[reportArgumentType]
        flagged = norm_full[norm_full.isin(list(decision))]
        rows = flagged.index.to_numpy()  # pyright: ignore[reportAttributeAccessIssue]
        if rows.size:
            high_conf_mask = flagged.map(decision).to_numpy(dtype=bool)  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
            signals.append(
                ColumnSignal(
                    column=col_name,
                    detector="lexical_anomaly",
                    rows=rows,
                    high_conf_rows=rows[high_conf_mask],
                )
            )
    return signals
