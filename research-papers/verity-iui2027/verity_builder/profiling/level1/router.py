# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 1 column-type router.

Classifies each column as ``categorical`` / ``numeric`` / ``datetime`` from the
`structural` profile that is already available at Stage 1.4. It uses
`structural` rather than the role manifest because roles are only assigned in
Stage 3. `physical_dtype` + `cardinality_class` are
sufficient and deterministic. If a role manifest *is* passed (re-run case) the
router *enriches* `semantic_type` from it but never depends on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_DATETIME_DTYPES = {"date32", "date64"}
_NUMERIC_DTYPES = {"int64", "int32", "float64", "float32"}


@dataclass(frozen=True)
class ColumnInfo:
    """What Level 1 needs to know about one column to pick algorithms and predicates."""

    name: str
    type_class: str  # "categorical" | "numeric" | "datetime"
    physical_dtype: str
    cardinality_class: str  # "low" | "medium" | "high"
    distinct_count: int
    null_rate: float
    is_candidate_pk: bool
    semantic_type: str | None  # enriched if available, else None


def _is_datetime(physical_dtype: str, col: dict[str, Any]) -> bool:
    if physical_dtype in _DATETIME_DTYPES:
        return True
    if physical_dtype.startswith("timestamp"):  # timestamp[us], timestamp[ns, tz=…]
        return True
    # A temporal sub-profile attached by the structural profiler also marks a
    # column as datetime even if its physical dtype was read back as a string.
    if col.get("temporal") or col.get("temporal_profile"):
        return True
    return False


def _classify(physical_dtype: str, cardinality_class: str, col: dict[str, Any]) -> str:
    if _is_datetime(physical_dtype, col):
        return "datetime"
    if physical_dtype in _NUMERIC_DTYPES and cardinality_class != "low":
        # A low-cardinality int (e.g. a 0/1 flag) is categorical, not numeric.
        return "numeric"
    return "categorical"


class ColumnTypeRouter:
    """Deterministic column → type-class routing from `structural`.

    Column iteration is alphabetical; `same_semantic_groups` returns groups
    sorted by group key then member name.
    """

    def __init__(
        self,
        structural: dict[str, Any],
        role_manifest_table: dict[str, Any] | None = None,
    ) -> None:
        """Build the column list from the structural profile and, if given, the role manifest."""
        self._structural = structural or {}
        self._manifest = role_manifest_table or {}
        self._columns: list[ColumnInfo] = self._build()

    def _semantic_type(self, name: str, col: dict[str, Any]) -> str | None:
        """Prefer the role manifest, fall back to a `semantic_type` on structural.

        The structural profiler's *inferred* semantic type is intentionally not
        used here: the contract is that semantic_type is only populated when a
        confirmed label exists (manifest, or an explicit `semantic_type` carried
        on structural in a re-run). Absent both, it is None.
        """
        manifest_cols = self._manifest.get("columns", {})
        mcol = manifest_cols.get(name, {})
        evidence = mcol.get("role_evidence", {}) if isinstance(mcol, dict) else {}
        st = evidence.get("semantic_type") or mcol.get("semantic_type")
        if st:
            return st
        return col.get("semantic_type")

    def _build(self) -> list[ColumnInfo]:
        cols = self._structural.get("columns", {})
        out: list[ColumnInfo] = []
        for name in sorted(cols.keys()):
            col = cols[name] or {}
            physical_dtype = str(col.get("physical_dtype", ""))
            cardinality_class = str(col.get("cardinality_class", ""))
            out.append(
                ColumnInfo(
                    name=name,
                    type_class=_classify(physical_dtype, cardinality_class, col),
                    physical_dtype=physical_dtype,
                    cardinality_class=cardinality_class,
                    distinct_count=int(col.get("distinct_count", 0) or 0),
                    null_rate=float(col.get("null_rate", 0.0) or 0.0),
                    is_candidate_pk=bool(col.get("is_candidate_pk", False)),
                    semantic_type=self._semantic_type(name, col),
                )
            )
        return out

    def columns(self) -> list[ColumnInfo]:
        """All columns, alphabetical (includes all-null columns)."""
        return list(self._columns)

    def _bucket(self, type_class: str) -> list[ColumnInfo]:
        # All-null columns (null_rate == 1.0) are excluded from every bucket.
        return [c for c in self._columns if c.type_class == type_class and c.null_rate < 1.0]

    def categorical(self) -> list[ColumnInfo]:
        """Return the categorical columns."""
        return self._bucket("categorical")

    def numeric(self) -> list[ColumnInfo]:
        """Return the numeric columns."""
        return self._bucket("numeric")

    def datetime(self) -> list[ColumnInfo]:
        """Return the datetime columns."""
        return self._bucket("datetime")

    def same_semantic_groups(self) -> list[list[str]]:
        """Group columns for the DC cross-column predicate restriction.

        Prefer `semantic_type` when enriched; otherwise fall back to
        ``(type_class, physical_dtype)`` — so all datetime columns form one
        group, all float64 measures another. This is what stops nonsensical
        ``trade_date < counterparty_name`` predicates.
        All-null columns are excluded.
        """
        groups: dict[str, list[str]] = {}
        for c in self._columns:
            if c.null_rate >= 1.0:
                continue
            key = c.semantic_type if c.semantic_type else f"{c.type_class}|{c.physical_dtype}"
            groups.setdefault(key, []).append(c.name)
        return [sorted(groups[k]) for k in sorted(groups.keys())]
