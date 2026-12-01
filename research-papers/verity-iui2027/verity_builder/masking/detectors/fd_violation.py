# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Detector 4: functional dependency violations."""

from __future__ import annotations

from typing import Any

import pandas as pd

from verity_builder.masking.ensemble import ColumnSignal


def detect_fd_violations(
    table_id: str,
    frame: pd.DataFrame,
    relationships: dict[str, Any],
) -> list[ColumnSignal]:
    """Flag rows that break a functional dependency with support of at least 99%."""
    signals: list[ColumnSignal] = []
    for fd in relationships.get("functional_dependencies", []):
        support_rate = float(fd.get("support_rate") or 0.0)
        if support_rate < 0.99:
            continue
        lhs = [col for col in fd.get("lhs", []) if col in frame.columns]
        rhs = fd.get("rhs")
        if not lhs or rhs not in frame.columns:
            continue

        valid = frame[lhs + [rhs]].dropna()
        if valid.empty:
            continue

        # Per-row group statistics:
        #   distinct  - number of distinct RHS strings in the row's LHS group
        #   size      - LHS group size
        #   pair      - count of the row's exact (LHS, RHS) string within the group
        rhs_str = valid[rhs].astype(str)
        work = valid[lhs].copy()
        work["__rhs_s"] = rhs_str.to_numpy()  # pyright: ignore[reportAttributeAccessIssue]
        work["__one"] = 1
        by_lhs = work.groupby(lhs, dropna=False, sort=False)  # pyright: ignore[reportAttributeAccessIssue]
        distinct = by_lhs["__rhs_s"].transform("nunique")
        size = by_lhs["__one"].transform("size")
        pair = work.groupby(lhs + ["__rhs_s"], dropna=False, sort=False)["__one"].transform("size")  # pyright: ignore[reportAttributeAccessIssue]

        violating = distinct > 1  # pyright: ignore[reportOperatorIssue]  # group has >1 RHS value
        if not bool(violating.any()):
            continue
        # High confidence: large group AND this row's RHS is a ≤5% minority.
        # ``high_conf`` already implies ``violating``, so the high-conf rows are a
        # subset of the violating rows.
        high_conf = violating & (size >= 20) & ((pair / size) <= 0.05)  # pyright: ignore[reportOperatorIssue]

        viol_rows = valid.index[violating.to_numpy()].to_numpy()  # pyright: ignore[reportAttributeAccessIssue]
        hc_rows = valid.index[high_conf.to_numpy()].to_numpy()  # pyright: ignore[reportAttributeAccessIssue]
        # One signal per affected column; both LHS and RHS cells are flagged.
        for column in lhs + [rhs]:
            signals.append(
                ColumnSignal(
                    column=column,
                    detector="fd_violation",
                    rows=viol_rows,
                    high_conf_rows=hc_rows,
                )
            )
    return signals
