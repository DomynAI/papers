# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Static Role x ErrorType matrix loader and evaluators for Stage 3."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ERROR_TYPE_ORDER = [
    "NULL_MANDATORY",
    "DUPLICATE_KEY",
    "TYPE_FORMAT_MISMATCH",
    "STATISTICAL_OUTLIER",
    "NOVEL_CATEGORY",
    "CARDINALITY_SHIFT",
    "DOMAIN_CONSTRAINT",
    "CONTROLLED_VOCAB",
    "ENTITY_STATE",
    "CONDITIONAL_VIOLATION",
    "SIGN_CONVENTION",
    "DERIVED_FIELD",
    "LOGICAL_CONDITIONAL",
    "UNIT_SCALE",
    "RANGE_INVERSION",
    "RATIO_PROPORTION",
    "ORDERING_VIOLATION",
    "FUTURE_DATE",
    "MISSING_PERIOD",
    "CALENDAR_ALIGNMENT",
    "MONOTONICITY",
    "REFERENTIAL_INTEGRITY",
    "ORPHANED_RECORD",
    "AGGREGATE_MISMATCH",
    "TEMPORAL_JOIN",
    "DUAL_SOURCE_GAP",
]

COLUMN_ROLE_ORDER = [
    "PRIMARY_KEY",
    "FOREIGN_KEY",
    "DATE_TIMESTAMP",
    "NUMERIC_MEASURE",
    "SIGNED_NUMERIC",
    "PROBABILITY_SCORE",
    "GEO_COORDINATE_LAT",
    "GEO_COORDINATE_LON",
    "CATEGORICAL_STATUS",
    "CODE_STANDARD",
    "FORMATTED_STRING",
    "IDENTIFIER_STRING",
    "FREE_TEXT",
    "URL_LINK",
    "BOOLEAN",
    "DERIVED_NUMERIC",
    "UNKNOWN",
]

_MATRIX_PATH = Path(__file__).with_name("matrix_v1.json")
_SIGN_TOKENS = frozenset({"balance", "credit", "debit", "delta", "loss", "margin", "pnl", "profit"})


def _sort_errors(values: list[str]) -> list[str]:
    return sorted(values, key=lambda value: ERROR_TYPE_ORDER.index(value))


def _distinct_ratio(column: dict[str, Any]) -> float:
    row_count = int(column.get("row_count") or 0)
    if row_count <= 0:
        return 0.0
    return float(column.get("distinct_count") or 0) / row_count


def _is_composite_key_member(table: dict[str, Any], column_name: str) -> bool:
    candidate_keys = table.get("candidate_keys") or {}
    for pair in candidate_keys.get("composite_pairs") or []:
        if column_name in pair:
            return True
    return False


def _tokens(value: str) -> set[str]:
    lowered = value.lower()
    for separator in ("-", "/", "."):
        lowered = lowered.replace(separator, "_")
    return {token for token in lowered.split("_") if token}


def _pattern_name(context: dict[str, Any]) -> str:
    evidence = (context.get("column") or {}).get("semantic_type_evidence") or {}
    pattern = evidence.get("pattern_match") or {}
    return str(pattern.get("name") or "")


class RoleMatrix:
    """Which error types apply to each column role, possibly under a condition."""

    def __init__(self, payload: dict[str, Any]) -> None:
        """Wrap a role matrix payload."""
        self.version = str(payload.get("version") or "")
        self.matrix = dict(payload.get("matrix") or {})

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls) -> RoleMatrix:
        """Load the role matrix shipped with the package."""
        return cls(json.loads(_MATRIX_PATH.read_text()))

    def entry(self, role: str) -> dict[str, Any]:
        """Return the matrix entry for a role.

        Raises:
            KeyError: If the role is unknown.
        """
        if role not in self.matrix:
            raise KeyError(f"Unknown column role: {role}")
        return self.matrix[role]

    def static_cell(self, role: str, error_type: str) -> dict[str, Any]:
        """Return whether an error type is applicable, conditional or excluded for a role."""
        entry = self.entry(role)
        if error_type in (entry.get("conditional") or {}):
            return {
                "status": "conditional",
                "predicate": entry["conditional"][error_type],
            }
        if error_type in (entry.get("applicable") or []):
            return {"status": "applicable", "predicate": None}
        return {"status": "excluded", "predicate": None}

    def evaluate(self, role: str, context: dict[str, Any] | None = None) -> dict[str, list[str]]:
        """Split a role's error types into applicable and excluded, resolving conditions against ``context``."""
        entry = self.entry(role)
        applicable = list(entry.get("applicable") or [])
        excluded = list(entry.get("excluded") or [])
        conditional = dict(entry.get("conditional") or {})
        for error_type, predicate in conditional.items():
            if self._predicate_matches(predicate, context or {}):
                applicable.append(error_type)
            else:
                excluded.append(error_type)
        return {
            "applicable": _sort_errors(sorted(set(applicable))),
            "excluded": _sort_errors(sorted(set(excluded))),
        }

    def applicable_error_types(self, role: str, context: dict[str, Any] | None = None) -> list[str]:
        """Return the error types that apply to a role in the given context."""
        return self.evaluate(role, context)["applicable"]

    def _predicate_matches(self, predicate: str, context: dict[str, Any]) -> bool:
        column = context.get("column") or {}
        table = context.get("table") or {}
        dataset = context.get("dataset") or {}
        column_name = str(context.get("column_name") or "")
        semantic_type = str(context.get("semantic_type") or column.get("inferred_semantic_type") or "")
        temporal = column.get("temporal") or {}
        if predicate == "foreign_key.null_allowed == true":
            return not _is_composite_key_member(table, column_name)
        if predicate == "foreign_key.unique_like == true":
            return _distinct_ratio(column) >= 0.99
        if predicate == "column.high_distinct_non_pk == true":
            return (not bool(column.get("is_candidate_pk"))) and _distinct_ratio(column) >= 0.99
        if predicate == "column.null_rate == 0":
            return float(column.get("null_rate") or 0.0) == 0.0
        if predicate == "probability_score.domain_pair == true":
            return True
        if predicate == "formatted_string.encodes_date_like_values == true":
            return semantic_type in {"date", "datetime", "timestamp"} or _pattern_name(context) in {"date", "datetime"}
        if predicate == "derived_numeric.sign_constraint == true":
            negative_rate = float(
                ((column.get("distributional") or {}).get("numeric") or {}).get("negative_rate") or 0.0
            )
            return negative_rate > 0.0 or bool(_tokens(column_name) & _SIGN_TOKENS)
        if predicate == "temporal.frequency_confidence > 0.85":
            return float(temporal.get("frequency_confidence") or 0.0) > 0.85
        if predicate == "temporal.monotonicity == non_decreasing":
            return str(temporal.get("monotonicity") or "") == "non_decreasing"
        if predicate == "temporal.monotonicity != neither":
            return str(temporal.get("monotonicity") or "") in {"non_decreasing", "non_increasing"}
        if predicate == "dataset.multi_table == true":
            return bool(dataset.get("multi_table"))
        if predicate == "dataset.multi_table_with_reference_vocab == true":
            return bool(dataset.get("multi_table"))
        if predicate == "ordering_pair.exists == true":
            rels = table.get("relationships") or {}
            return len(rels.get("ordering_pairs") or []) > 0
        if predicate == "primary_key.is_string == true":
            dtype = str(column.get("physical_dtype") or "").lower()
            return dtype in {"string", "large_string", "utf8", "large_utf8", "object"} or dtype.startswith("string")
        return True


__all__ = ["COLUMN_ROLE_ORDER", "ERROR_TYPE_ORDER", "RoleMatrix"]
