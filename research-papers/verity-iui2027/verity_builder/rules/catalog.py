# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 4 — Rule catalog builder.

Generates 04_rule_catalog_L0.json from the sealed profiling pack,
pre-existing issues, and column role manifest.

Contract:
  1. Determinism  — re-run on the same profiling pack → byte-identical rules.
  2. Justifiability — every rule is traceable to a profiling evidence pointer.
  3. Coverage — every applicable rule family fires when its evidence is present.
  4. Calibration — confidence reflects sample size, null rate, flagged-cell rate.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from verity_builder.core.determinism import GlobalSeed
from verity_builder.core.versioning import PIPELINE_VERSION

SCHEMA_VERSION_CATALOG = "rule_catalog_L0/1.0"

_FORMAT_SEMANTIC_TYPES = frozenset(
    {
        "date",
        "datetime",
        "email",
        "url",
        "uuid",
        "currency_code",
        "country_code",
        "postal_code",
        "phone",
        "integer_string",
        "decimal_string",
        "latitude",
        "longitude",
    }
)
_VOCABULARY_TYPES = frozenset({"currency_code", "country_code"})
_DATE_TYPES = frozenset({"date", "datetime"})
_AMOUNT_TOKENS = frozenset({"amount", "price", "cost", "revenue", "fee", "charge", "payment", "salary"})
_NONNEG_TOKENS = _AMOUNT_TOKENS | frozenset(
    {"age", "count", "qty", "quantity", "volume", "size", "duration", "rate", "balance"}
)
_TS_TOKENS = frozenset({"ts", "timestamp", "created", "inserted", "updated"})


def _nonneg_role(role: str, sem_type: str, col_name: str) -> bool:
    """Return True when the column is physically non-negative by role, semantic type, or name."""
    if role == "PROBABILITY_SCORE":
        return True
    if sem_type in {"age", "count", "currency", "percentage"}:
        return True
    return bool(_tokens(col_name) & _NONNEG_TOKENS)


def _tokens(name: str) -> set[str]:
    lowered = name.lower()
    for sep in ("-", "/", "."):
        lowered = lowered.replace(sep, "_")
    return {tok for tok in lowered.split("_") if tok}


_TYPE_TOKEN: dict[str, str] = {
    "NOT_NULL": "nn",
    "NEAR_NOT_NULL": "nnn",
    "MOSTLY_NULL_DOC": "mnd",
    "UNIQUE": "uniq",
    "COMPOSITE_UNIQUE": "cuniq",
    "FORMAT_VALID": "fmt",
    "IN_VOCABULARY": "vocab",
    "RANGE": "rng",
    "NON_NEGATIVE": "nonneg",
    "NON_ZERO": "nonzero",
    "BOOLEAN_DOMAIN": "bool",
    "IN_DOMAIN": "dom",
    "ORDERING": "ord",
    "NO_FUTURE_DATE": "nfd",
    "TEMPORAL_FREQUENCY": "tfreq",
    "CALENDAR_ALIGNED": "cal",
    "MONOTONIC": "mono",
    "FOREIGN_KEY": "fk",
    "INCLUSION_DEPENDENCY": "ind",
    "FD": "fd",
    "CARDINALITY_AT_MOST": "card",
}

_FORMAT_PATTERNS: dict[str, str] = {
    "email": r"^[^@]+@[^@]+\.[^@]+$",
    "url": r"^https?://",
    "uuid": r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    "postal_code": r"^\d{5}(-\d{4})?$",
    "phone": r"^\+?[\d\s\-\(\)]{7,15}$",
    "date": r"^\d{4}-\d{2}-\d{2}$",
    "datetime": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}",
    "integer_string": r"^-?\d+$",
    "decimal_string": r"^-?\d+(\.\d+)?$",
    "latitude": r"^-?([0-8]?\d(\.\d+)?|90(\.0+)?)$",
    "longitude": r"^-?((1[0-7]\d|\d{1,2})(\.\d+)?|180(\.0+)?)$",
}


def calibrate(base: float, row_count: int, null_rate: float, masked_row_rate: float) -> float:
    """Calibrate rule confidence based on sample size, null rate, and masking."""
    row_factor = min(1.0, math.log10(max(row_count, 1)) / 4.0)
    base *= row_factor
    if null_rate > 0.1:
        base -= 0.1
    if masked_row_rate > 0.15:
        base -= 0.05
    return max(0.5, min(1.0, base))


class Rule:
    """A single data-quality rule in the catalog."""

    __slots__ = (
        "column",
        "confidence",
        "evidence",
        "formal_predicate",
        "natural_language",
        "related_table",
        "rule_family",
        "rule_id",
        "rule_type",
        "secondary_column",
        "subsumed_by",
        "table",
    )

    def __init__(
        self,
        *,
        rule_id: str,
        rule_family: str,
        rule_type: str,
        formal_predicate: str,
        natural_language: str,
        evidence: dict,
        confidence: float,
        table: str,
        column: str,
        secondary_column: str | None = None,
        related_table: str | None = None,
        subsumed_by: str | None = None,
    ) -> None:
        """Create one L0 rule. The arguments become fields of the written rule."""
        self.rule_id = rule_id
        self.rule_family = rule_family
        self.rule_type = rule_type
        self.formal_predicate = formal_predicate
        self.natural_language = natural_language
        self.evidence = evidence
        self.confidence = confidence
        self.table = table
        self.column = column
        self.secondary_column = secondary_column
        self.related_table = related_table
        self.subsumed_by = subsumed_by

    def to_dict(self) -> dict:
        """Return the rule as written to the L0 catalogue."""
        d: dict[str, Any] = {
            "rule_id": self.rule_id,
            "rule_family": self.rule_family,
            "rule_type": self.rule_type,
            "formal_predicate": self.formal_predicate,
            "natural_language": self.natural_language,
            "evidence": self.evidence,
            "confidence": round(self.confidence, 4),
            "table": self.table,
            "column": self.column,
        }
        if self.secondary_column is not None:
            d["secondary_column"] = self.secondary_column
        if self.related_table is not None:
            d["related_table"] = self.related_table
        if self.subsumed_by is not None:
            d["subsumed_by"] = self.subsumed_by
        return d


class RuleCatalogBuilder:
    """Build the rule catalog from profiling pack, issues, and role manifest."""

    def __init__(
        self,
        pack: dict,
        issues: dict,
        manifest: dict,
        seed: int,
    ) -> None:
        """Prepare the synthesiser.

        Args:
            pack: Sealed profiling pack.
            issues: Stage 2 summary.
            manifest: Column role manifest.
            seed: Run seed.
        """
        self._pack = pack
        self._issues = issues
        self._manifest = manifest
        self._global_seed = GlobalSeed(seed=seed)
        # per-(table, col, type_token) sequence counter — drives deterministic rule IDs
        self._seq: dict[tuple[str, str, str], int] = defaultdict(int)

    def _next_seq(self, table: str, col: str, rule_type: str) -> int:
        tok = _TYPE_TOKEN.get(rule_type, rule_type[:4].lower())
        key = (table, col, tok)
        n = self._seq[key]
        self._seq[key] += 1
        return n

    def _make_id(self, table: str, col: str, rule_type: str) -> str:
        tok = _TYPE_TOKEN.get(rule_type, rule_type[:4].lower())
        col_short = col[:8].lower().replace(" ", "_")
        seq = self._next_seq(table, col, rule_type)
        return f"R-L0-{table[:6]}-{col_short}-{tok}-{seq:03d}"

    def _masked_rate(self, table_id: str, col_name: str, row_count: int) -> float:
        col_issues = (self._issues.get("tables") or {}).get(table_id, {}).get("cells_flagged", {}).get(col_name, {})
        n = len(col_issues.get("row_ids") or [])
        return n / row_count if row_count > 0 else 0.0

    def _col_role(self, table_id: str, col_name: str) -> str:
        return (
            (self._manifest.get("tables") or {})
            .get(table_id, {})
            .get("columns", {})
            .get(col_name, {})
            .get("role", "UNKNOWN")
        )

    def _completeness(self, table_id: str, col_name: str, col: dict, row_count: int) -> list[Rule]:
        rules: list[Rule] = []
        null_rate = float(col.get("null_rate") or 0.0)
        masked = self._masked_rate(table_id, col_name, row_count)

        if null_rate == 0.0:
            base = 0.80 if row_count <= 100 else 0.95
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "NOT_NULL"),
                    rule_family="COMPLETENESS",
                    rule_type="NOT_NULL",
                    formal_predicate=f"{col_name} IS NOT NULL",
                    natural_language=f"Column '{col_name}' must not contain null values.",
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/null_rate",
                        "statistic": {"null_rate": null_rate, "row_count": row_count},
                    },
                    confidence=calibrate(base, row_count, null_rate, masked),
                    table=table_id,
                    column=col_name,
                )
            )
        elif 0.0 < null_rate < 0.001:
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "NEAR_NOT_NULL"),
                    rule_family="COMPLETENESS",
                    rule_type="NEAR_NOT_NULL",
                    formal_predicate=f"COUNT(CASE WHEN {col_name} IS NULL THEN 1 END) / COUNT(*) < 0.001",
                    natural_language=(f"Column '{col_name}' is almost always populated (null rate < 0.1%)."),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/null_rate",
                        "statistic": {"null_rate": null_rate, "row_count": row_count},
                    },
                    confidence=calibrate(0.60, row_count, null_rate, masked),
                    table=table_id,
                    column=col_name,
                )
            )
        elif null_rate > 0.5:
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "MOSTLY_NULL_DOC"),
                    rule_family="COMPLETENESS",
                    rule_type="MOSTLY_NULL_DOC",
                    formal_predicate="",
                    natural_language=(
                        f"Column '{col_name}' is sparsely populated ({null_rate:.1%} nulls). "
                        "Document the expected population rate for this field."
                    ),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/null_rate",
                        "statistic": {"null_rate": null_rate},
                        "non_executable_by_design": True,
                    },
                    confidence=0.5,
                    table=table_id,
                    column=col_name,
                )
            )
        return rules

    def _uniqueness(self, table_id: str, struct: dict) -> list[Rule]:
        rules: list[Rule] = []
        cand = struct.get("candidate_keys") or {}
        row_count = int(struct.get("row_count") or 0)
        cols = struct.get("columns") or {}

        for col_name in sorted(cand.get("single") or []):
            col = cols.get(col_name) or {}
            null_rate = float(col.get("null_rate") or 0.0)
            masked = self._masked_rate(table_id, col_name, row_count)
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "UNIQUE"),
                    rule_family="UNIQUENESS",
                    rule_type="UNIQUE",
                    formal_predicate=f"COUNT(*) = COUNT(DISTINCT {col_name})",
                    natural_language=f"Column '{col_name}' must be unique (candidate primary key).",
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/candidate_keys/single",
                        "statistic": {
                            "is_candidate_pk": True,
                            "distinct_count": col.get("distinct_count"),
                            "row_count": row_count,
                        },
                    },
                    confidence=calibrate(0.99, row_count, null_rate, masked),
                    table=table_id,
                    column=col_name,
                )
            )

        for pair in sorted(cand.get("composite_pairs") or [], key=lambda p: tuple(p[:2])):
            if len(pair) < 2:
                continue
            col_a, col_b = str(pair[0]), str(pair[1])
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_a, "COMPOSITE_UNIQUE"),
                    rule_family="UNIQUENESS",
                    rule_type="COMPOSITE_UNIQUE",
                    formal_predicate=f"COUNT(*) = COUNT(DISTINCT ({col_a}, {col_b}))",
                    natural_language=(f"The pair ('{col_a}', '{col_b}') must be unique (composite candidate key)."),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/candidate_keys/composite_pairs",
                        "statistic": {"composite_key": [col_a, col_b]},
                    },
                    confidence=calibrate(1.0, row_count, 0.0, 0.0),
                    table=table_id,
                    column=col_a,
                    secondary_column=col_b,
                )
            )
        return rules

    def _format_type(self, table_id: str, col_name: str, col: dict, row_count: int) -> list[Rule]:
        sem_type = str(col.get("inferred_semantic_type") or "")
        if sem_type not in _FORMAT_SEMANTIC_TYPES:
            return []
        null_rate = float(col.get("null_rate") or 0.0)
        masked = self._masked_rate(table_id, col_name, row_count)
        conf_base = 0.5 + 0.5 * float(col.get("semantic_type_confidence") or 0.5)
        conf = calibrate(conf_base, row_count, null_rate, masked)

        if sem_type in _VOCABULARY_TYPES:
            iso_name = "ISO_4217" if sem_type == "currency_code" else "ISO_3166-1_alpha-2"
            return [
                Rule(
                    rule_id=self._make_id(table_id, col_name, "IN_VOCABULARY"),
                    rule_family="FORMAT",
                    rule_type="IN_VOCABULARY",
                    formal_predicate=f"{col_name} IN ({iso_name})",
                    natural_language=(f"Column '{col_name}' must contain valid {iso_name} codes ({sem_type})."),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/inferred_semantic_type",
                        "statistic": {
                            "semantic_type": sem_type,
                            "semantic_type_confidence": col.get("semantic_type_confidence"),
                            "vocabulary": iso_name,
                        },
                    },
                    confidence=conf,
                    table=table_id,
                    column=col_name,
                )
            ]

        pattern = _FORMAT_PATTERNS.get(sem_type, "")
        predicate = f"REGEXP_LIKE({col_name}, '{pattern}')" if pattern else f"TYPE_CHECK({col_name}, '{sem_type}')"
        return [
            Rule(
                rule_id=self._make_id(table_id, col_name, "FORMAT_VALID"),
                rule_family="FORMAT",
                rule_type="FORMAT_VALID",
                formal_predicate=predicate,
                natural_language=f"Column '{col_name}' must contain valid {sem_type} values.",
                evidence={
                    "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/inferred_semantic_type",
                    "statistic": {
                        "semantic_type": sem_type,
                        "semantic_type_confidence": col.get("semantic_type_confidence"),
                        "pattern": pattern,
                    },
                },
                confidence=conf,
                table=table_id,
                column=col_name,
            )
        ]

    def _range_domain(self, table_id: str, col_name: str, col: dict, row_count: int) -> list[Rule]:
        rules: list[Rule] = []
        null_rate = float(col.get("null_rate") or 0.0)
        masked = self._masked_rate(table_id, col_name, row_count)
        sem_type = str(col.get("inferred_semantic_type") or "")
        role = self._col_role(table_id, col_name)

        # Identifiers have no meaningful numeric range or domain constraint.
        if role in {"PRIMARY_KEY", "FOREIGN_KEY"}:
            return rules

        # Hard domain: probability score role → [0, 1]
        if role == "PROBABILITY_SCORE":
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "RANGE"),
                    rule_family="RANGE",
                    rule_type="RANGE",
                    formal_predicate=f"0.0 <= {col_name} AND {col_name} <= 1.0",
                    natural_language=(f"Column '{col_name}' is a probability score and must be in [0.0, 1.0]."),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}",
                        "statistic": {
                            "role": role,
                            "hard_domain": [0.0, 1.0],
                            "bound_kind": {"low": "hard", "high": "hard"},
                        },
                    },
                    confidence=calibrate(0.99, row_count, null_rate, masked),
                    table=table_id,
                    column=col_name,
                )
            )
            return rules

        # Boolean domain
        if sem_type == "boolean" or role == "BOOLEAN":
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "BOOLEAN_DOMAIN"),
                    rule_family="RANGE",
                    rule_type="BOOLEAN_DOMAIN",
                    formal_predicate=f"{col_name} IN (TRUE, FALSE, 1, 0)",
                    natural_language=(f"Column '{col_name}' must contain only boolean values (true/false or 1/0)."),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/inferred_semantic_type",
                        "statistic": {
                            "semantic_type": sem_type,
                            "bound_kind": {"domain": "hard"},
                        },
                    },
                    confidence=calibrate(0.95, row_count, null_rate, masked),
                    table=table_id,
                    column=col_name,
                )
            )
            return rules

        dist = col.get("distributional") or {}

        # Categorical → IN_DOMAIN
        cat_dist = dist.get("categorical")
        if cat_dist is not None and null_rate < 0.5:
            top_k_items = cat_dist.get("top_k") or []
            coverage = float(cat_dist.get("coverage_top_k") or 0.0)
            if top_k_items:
                values = [str(item["value"]) for item in top_k_items]
                quoted = ", ".join(f"'{v}'" for v in values)
                conf_base = 0.6 + 0.4 * coverage
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "IN_DOMAIN"),
                        rule_family="RANGE",
                        rule_type="IN_DOMAIN",
                        formal_predicate=f"{col_name} IN ({quoted})",
                        natural_language=(
                            f"Column '{col_name}' must contain one of the observed domain values: {', '.join(values)}."
                        ),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/distributional/categorical/top_k",  # noqa: E501
                            "statistic": {
                                "observed_values": values,
                                "coverage_top_k": coverage,
                                "distinct_count": col.get("distinct_count"),
                            },
                        },
                        confidence=calibrate(conf_base, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )
            return rules

        # Numeric range (p1/p99 relaxed by 10%)
        num_dist = dist.get("numeric")
        if num_dist is not None and null_rate < 0.5:
            p1 = num_dist.get("p1")
            p99 = num_dist.get("p99")
            if p1 is not None and p99 is not None:
                p1_f, p99_f = float(p1), float(p99)
                spread = p99_f - p1_f
                p1_relaxed = round(p1_f - 0.1 * spread, 6)
                p99_relaxed = round(p99_f + 0.1 * spread, 6)
                nonneg = _nonneg_role(role, sem_type, col_name)
                low = max(0.0, p1_relaxed) if nonneg else p1_relaxed
                clamped = nonneg and low == 0.0 and p1_relaxed < 0.0
                low_kind = "hard" if (nonneg and low == 0.0) else "soft_monitoring"
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "RANGE"),
                        rule_family="RANGE",
                        rule_type="RANGE",
                        formal_predicate=(f"{low} <= {col_name} AND {col_name} <= {p99_relaxed}"),
                        natural_language=(
                            f"Column '{col_name}' values should fall within "
                            f"[{low}, {p99_relaxed}] (relaxed p1–p99 range, ±10% spread)."
                        ),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/distributional/numeric",  # noqa: E501
                            "statistic": {
                                "p1": p1_f,
                                "p99": p99_f,
                                "p1_relaxed": p1_relaxed,
                                "p99_relaxed": p99_relaxed,
                                "relaxation_factor": 0.1,
                                "clamped_nonneg": clamped,
                                "bound_kind": {"low": low_kind, "high": "soft_monitoring"},
                            },
                        },
                        confidence=calibrate(0.90, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )

            # NON_NEGATIVE
            neg_rate = float(num_dist.get("negative_rate") or 0.0)
            if neg_rate == 0.0 and null_rate < 0.05:
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "NON_NEGATIVE"),
                        rule_family="RANGE",
                        rule_type="NON_NEGATIVE",
                        formal_predicate=f"{col_name} >= 0",
                        natural_language=(
                            f"Column '{col_name}' must not contain negative values "
                            "(no negatives observed; null rate < 5%)."
                        ),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/distributional/numeric/negative_rate",  # noqa: E501
                            "statistic": {
                                "negative_rate": neg_rate,
                                "null_rate": null_rate,
                                "bound_kind": {"low": "hard"},
                            },
                        },
                        confidence=calibrate(0.95, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )

            # NON_ZERO for amount-like column names
            zero_rate = float(num_dist.get("zero_rate") or 0.0)
            is_amount = bool(_tokens(col_name) & _AMOUNT_TOKENS)
            if zero_rate == 0.0 and is_amount:
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "NON_ZERO"),
                        rule_family="RANGE",
                        rule_type="NON_ZERO",
                        formal_predicate=f"{col_name} != 0",
                        natural_language=(
                            f"Column '{col_name}' appears to be an amount/measure field and must not be zero."
                        ),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/distributional/numeric/zero_rate",  # noqa: E501
                            "statistic": {"zero_rate": zero_rate},
                        },
                        confidence=calibrate(0.75, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )

        return rules

    def _ordering_temporal(self, table_id: str, struct: dict, rels: dict, columns: dict, row_count: int) -> list[Rule]:
        rules: list[Rule] = []

        # Numeric ordering pairs (from relationship profiler)
        for pair in sorted(
            rels.get("ordering_pairs") or [],
            key=lambda p: (p.get("col_a", ""), p.get("col_b", "")),
        ):
            col_a = str(pair.get("col_a") or "")
            col_b = str(pair.get("col_b") or "")
            support = float(pair.get("support_rate") or 0.0)
            if support < 0.98 or not col_a or not col_b:
                continue
            masked_a = self._masked_rate(table_id, col_a, row_count)
            null_a = float((columns.get(col_a) or {}).get("null_rate") or 0.0)
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_a, "ORDERING"),
                    rule_family="ORDERING",
                    rule_type="ORDERING",
                    formal_predicate=f"{col_a} <= {col_b}",
                    natural_language=(f"Column '{col_a}' must be ≤ '{col_b}' (ordering pair, support={support:.3f})."),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/relationships/ordering_pairs",
                        "statistic": {"col_a": col_a, "col_b": col_b, "support_rate": support},
                    },
                    confidence=calibrate(support, row_count, null_a, masked_a),
                    table=table_id,
                    column=col_a,
                    secondary_column=col_b,
                )
            )

        # Per-column temporal rules (date/datetime)
        for col_name in sorted(columns.keys()):
            col = columns[col_name]
            sem_type = str(col.get("inferred_semantic_type") or "")
            temporal = col.get("temporal") or {}
            is_date_col = sem_type in _DATE_TYPES or bool(temporal)
            if not is_date_col:
                continue
            null_rate = float(col.get("null_rate") or 0.0)
            masked = self._masked_rate(table_id, col_name, row_count)

            # NO_FUTURE_DATE — always emit for date columns
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, col_name, "NO_FUTURE_DATE"),
                    rule_family="ORDERING",
                    rule_type="NO_FUTURE_DATE",
                    formal_predicate=f"{col_name} <= CURRENT_DATE + INTERVAL '1' DAY",
                    natural_language=(
                        f"Column '{col_name}' must not contain future dates "
                        "(threshold: current date + 1 day, evaluated at validation time)."
                    ),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/inferred_semantic_type",
                        "statistic": {"semantic_type": sem_type},
                    },
                    confidence=calibrate(0.95, row_count, null_rate, masked),
                    table=table_id,
                    column=col_name,
                )
            )

            freq_conf = float(temporal.get("frequency_confidence") or 0.0)
            freq = temporal.get("frequency")
            if freq_conf > 0.85 and freq:
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "TEMPORAL_FREQUENCY"),
                        rule_family="ORDERING",
                        rule_type="TEMPORAL_FREQUENCY",
                        formal_predicate=f"TEMPORAL_FREQUENCY({col_name}, '{freq}')",
                        natural_language=(
                            f"Column '{col_name}' should follow a {freq} frequency pattern "
                            f"(confidence={freq_conf:.3f})."
                        ),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/temporal",
                            "statistic": {
                                "frequency": freq,
                                "frequency_confidence": freq_conf,
                            },
                        },
                        confidence=calibrate(freq_conf, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )

            cal_conf = float(temporal.get("calendar_alignment_confidence") or 0.0)
            if cal_conf > 0.90:
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "CALENDAR_ALIGNED"),
                        rule_family="ORDERING",
                        rule_type="CALENDAR_ALIGNED",
                        formal_predicate=f"CALENDAR_ALIGNED({col_name}, 'business_days')",
                        natural_language=(
                            f"Column '{col_name}' appears to align to business days "
                            f"(calendar_alignment_confidence={cal_conf:.3f})."
                        ),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/temporal",
                            "statistic": {"calendar_alignment_confidence": cal_conf},
                        },
                        confidence=calibrate(cal_conf, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )

            monotonicity = temporal.get("monotonicity")
            is_ts_col = bool(_tokens(col_name) & _TS_TOKENS)
            if monotonicity == "non_decreasing" and is_ts_col:
                rules.append(
                    Rule(
                        rule_id=self._make_id(table_id, col_name, "MONOTONIC"),
                        rule_family="ORDERING",
                        rule_type="MONOTONIC",
                        formal_predicate=f"MONOTONIC({col_name}, 'non_decreasing')",
                        natural_language=(f"Column '{col_name}' (timestamp-like) must be non-decreasing in row order."),
                        evidence={
                            "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/temporal",
                            "statistic": {"monotonicity": monotonicity},
                        },
                        confidence=calibrate(0.85, row_count, null_rate, masked),
                        table=table_id,
                        column=col_name,
                    )
                )

        return rules

    def _referential(self, table_id: str, rels: dict, row_count: int, columns: dict) -> list[Rule]:
        rules: list[Rule] = []
        for fk in sorted(
            rels.get("candidate_foreign_keys") or [],
            key=lambda f: (f.get("from_col", ""), f.get("to_table", ""), f.get("to_col", "")),
        ):
            score = float(fk.get("combined_score") or 0.0)
            if score < 0.95:
                continue
            from_col = str(fk.get("from_col") or "")
            to_table = str(fk.get("to_table") or "")
            to_col = str(fk.get("to_col") or "")
            if not from_col or not to_table or not to_col:
                continue
            null_rate = float((columns.get(from_col) or {}).get("null_rate") or 0.0)
            masked = self._masked_rate(table_id, from_col, row_count)
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, from_col, "FOREIGN_KEY"),
                    rule_family="REFERENTIAL",
                    rule_type="FOREIGN_KEY",
                    formal_predicate=(f"EVERY {table_id}.{from_col} IN (SELECT {to_col} FROM {to_table})"),
                    natural_language=(
                        f"Every value in '{table_id}.{from_col}' must exist in "
                        f"'{to_table}.{to_col}' (candidate FK, score={score:.3f})."
                    ),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/relationships/candidate_foreign_keys",
                        "statistic": {
                            "from_col": from_col,
                            "to_table": to_table,
                            "to_col": to_col,
                            "combined_score": score,
                        },
                    },
                    confidence=calibrate(score, row_count, null_rate, masked),
                    table=table_id,
                    column=from_col,
                    related_table=to_table,
                    secondary_column=to_col,
                )
            )
        return rules

    def _inclusion(self, table_id: str, rels: dict, row_count: int, columns: dict) -> list[Rule]:
        """Emit an INCLUSION_DEPENDENCY rule per exact IND.

        An exact IND ``from_col ⊆ to_table.to_col`` is the same constraint a
        FOREIGN_KEY rule expresses; when both fire for one triple the IND is
        marked ``subsumed_by`` the FK in :meth:`build` (the FK form carries the
        name-similarity evidence). INDs whose columns are *not* name-similar — and
        so never surfaced as FK candidates — stand on their own here.
        """
        rules: list[Rule] = []
        for ind in sorted(
            rels.get("inclusion_dependencies") or [],
            key=lambda d: (d.get("from_col", ""), d.get("to_table", ""), d.get("to_col", "")),
        ):
            if not ind.get("exact"):
                continue
            from_col = str(ind.get("from_col") or "")
            to_table = str(ind.get("to_table") or "")
            to_col = str(ind.get("to_col") or "")
            if not from_col or not to_table or not to_col:
                continue
            null_rate = float((columns.get(from_col) or {}).get("null_rate") or 0.0)
            masked = self._masked_rate(table_id, from_col, row_count)
            coverage = float(ind.get("coverage") or 1.0)
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, from_col, "INCLUSION_DEPENDENCY"),
                    rule_family="REFERENTIAL",
                    rule_type="INCLUSION_DEPENDENCY",
                    formal_predicate=(f"EVERY {table_id}.{from_col} IN (SELECT {to_col} FROM {to_table})"),
                    natural_language=(
                        f"Every value in '{table_id}.{from_col}' is contained in "
                        f"'{to_table}.{to_col}' (inclusion dependency, "
                        f"{int(ind.get('n_distinct') or 0)} distinct values)."
                    ),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/relationships/inclusion_dependencies",
                        "statistic": {
                            "from_col": from_col,
                            "to_table": to_table,
                            "to_col": to_col,
                            "coverage": coverage,
                            "n_distinct": ind.get("n_distinct"),
                        },
                    },
                    confidence=calibrate(coverage, row_count, null_rate, masked),
                    table=table_id,
                    column=from_col,
                    related_table=to_table,
                    secondary_column=to_col,
                )
            )
        return rules

    def _functional_dependency(self, table_id: str, rels: dict, row_count: int, columns: dict) -> list[Rule]:
        rules: list[Rule] = []
        for fd in sorted(
            rels.get("functional_dependencies") or [],
            key=lambda f: (sorted(f.get("lhs") or []), f.get("rhs", "")),
        ):
            support = float(fd.get("support_rate") or 0.0)
            if support < 0.99:
                continue
            lhs = sorted(fd.get("lhs") or [])
            rhs = str(fd.get("rhs") or "")
            if not lhs or not rhs:
                continue
            lhs_col = lhs[0]
            null_rate = float((columns.get(lhs_col) or {}).get("null_rate") or 0.0)
            masked = self._masked_rate(table_id, lhs_col, row_count)
            lhs_str = ", ".join(lhs)
            rules.append(
                Rule(
                    rule_id=self._make_id(table_id, lhs_col, "FD"),
                    rule_family="FUNCTIONAL_DEPENDENCY",
                    rule_type="FD",
                    formal_predicate=f"FD({{{lhs_str}}} → {rhs})",
                    natural_language=(
                        f"The values of '{rhs}' are functionally determined by {{{lhs_str}}} (support={support:.4f})."
                    ),
                    evidence={
                        "profiling_pointer": f"/tables/{table_id}/relationships/functional_dependencies",
                        "statistic": {
                            "lhs": lhs,
                            "rhs": rhs,
                            "support_rate": support,
                            "n_groups": fd.get("n_groups"),
                            "conflicting_groups": fd.get("conflicting_groups"),
                        },
                    },
                    confidence=calibrate(support, row_count, null_rate, masked),
                    table=table_id,
                    column=lhs_col,
                    secondary_column=rhs,
                )
            )
        return rules

    def _cardinality(self, table_id: str, col_name: str, col: dict, row_count: int) -> list[Rule]:
        dist = col.get("distributional") or {}
        cat_dist = dist.get("categorical")
        if cat_dist is None:
            return []
        distinct = int(col.get("distinct_count") or 0)
        null_rate = float(col.get("null_rate") or 0.0)
        masked = self._masked_rate(table_id, col_name, row_count)
        return [
            Rule(
                rule_id=self._make_id(table_id, col_name, "CARDINALITY_AT_MOST"),
                rule_family="CARDINALITY",
                rule_type="CARDINALITY_AT_MOST",
                formal_predicate=f"COUNT(DISTINCT {col_name}) <= {distinct}",
                natural_language=(
                    f"Column '{col_name}' should have at most {distinct} distinct values (exact observed cardinality)."
                ),
                evidence={
                    "profiling_pointer": f"/tables/{table_id}/structural/columns/{col_name}/distinct_count",
                    "statistic": {
                        "distinct_count": distinct,
                        "cardinality_class": col.get("cardinality_class"),
                    },
                },
                confidence=calibrate(0.70, row_count, null_rate, masked),
                table=table_id,
                column=col_name,
            )
        ]

    def build(self) -> dict:
        """Build and return the catalog dict."""
        all_rules: list[Rule] = []

        # Emit tables in sorted order and, within a table, families in alphabetical order, so the
        # catalogue order is deterministic.
        pack_tables = self._pack.get("tables") or {}

        for table_id in sorted(pack_tables.keys()):
            tdata = pack_tables[table_id]
            struct = tdata.get("structural") or {}
            rels = tdata.get("relationships") or {}
            row_count = int(struct.get("row_count") or 0)
            columns: dict[str, dict] = struct.get("columns") or {}

            for col_name in sorted(columns.keys()):
                all_rules.extend(self._cardinality(table_id, col_name, columns[col_name], row_count))

            for col_name in sorted(columns.keys()):
                all_rules.extend(self._completeness(table_id, col_name, columns[col_name], row_count))

            for col_name in sorted(columns.keys()):
                all_rules.extend(self._format_type(table_id, col_name, columns[col_name], row_count))

            all_rules.extend(self._functional_dependency(table_id, rels, row_count, columns))

            all_rules.extend(self._ordering_temporal(table_id, struct, rels, columns, row_count))

            for col_name in sorted(columns.keys()):
                all_rules.extend(self._range_domain(table_id, col_name, columns[col_name], row_count))

            # Emit inclusion dependencies, which are REFERENTIAL rules, after the candidate FKs they back.
            all_rules.extend(self._referential(table_id, rels, row_count, columns))
            all_rules.extend(self._inclusion(table_id, rels, row_count, columns))

            all_rules.extend(self._uniqueness(table_id, struct))

        # Post-process: mark CARDINALITY_AT_MOST rules as subsumed when a
        # full-coverage IN_DOMAIN rule exists for the same (table, column).
        # IN_DOMAIN with coverage=1.0 is strictly stronger: any violation of
        # CARDINALITY_AT_MOST is already caught by IN_DOMAIN, but not vice versa.
        _full_domain: dict[tuple[str, str], str] = {}
        for r in all_rules:
            if r.rule_type == "IN_DOMAIN":
                cov = float(r.evidence.get("statistic", {}).get("coverage_top_k", 0.0))
                if cov >= 1.0:
                    _full_domain[(r.table, r.column)] = r.rule_id
        for r in all_rules:
            if r.rule_type == "CARDINALITY_AT_MOST":
                dominator = _full_domain.get((r.table, r.column))
                if dominator:
                    r.subsumed_by = dominator

        # An exact INCLUSION_DEPENDENCY expresses the same constraint as a
        # FOREIGN_KEY rule on the same (table, from_col → to_table.to_col) triple.
        # When both fire, mark the IND subsumed by the FK: the FK form is the
        # named, score-bearing representation, but the IND is retained for
        # provenance and for cross-table links FK name-matching missed.
        _fk_by_triple: dict[tuple[str, str, str, str], str] = {}
        for r in all_rules:
            if r.rule_type == "FOREIGN_KEY":
                _fk_by_triple[(r.table, r.column, r.related_table, r.secondary_column)] = r.rule_id  # pyright: ignore[reportArgumentType]
        for r in all_rules:
            if r.rule_type == "INCLUSION_DEPENDENCY":
                dominator = _fk_by_triple.get((r.table, r.column, r.related_table, r.secondary_column))  # pyright: ignore[reportArgumentType]
                if dominator:
                    r.subsumed_by = dominator

        family_counts: dict[str, int] = defaultdict(int)
        confidences: list[float] = []
        for r in all_rules:
            family_counts[r.rule_family] += 1
            confidences.append(r.confidence)

        confidences.sort()
        n = len(confidences)
        p25 = confidences[int(n * 0.25)] if n else 0.0
        p50 = confidences[int(n * 0.50)] if n else 0.0
        p75 = confidences[int(n * 0.75)] if n else 0.0

        catalog_dict = {
            "schema_version": SCHEMA_VERSION_CATALOG,
            "pipeline_version": PIPELINE_VERSION,
            "rules": [r.to_dict() for r in all_rules],
            "family_counts": dict(family_counts),
            "confidence_summary": {
                "p25": round(p25, 4),
                "p50": round(p50, 4),
                "p75": round(p75, 4),
            },
        }

        return catalog_dict


def build_catalog(run_dir: Path, seed: int) -> dict:
    """Load inputs from run_dir, run the builder, save artefact, return catalog dict."""
    pack_path = run_dir / "01_profiling_pack.json"
    issues_path = run_dir / "02_pre_existing_issues.json"
    manifest_path = run_dir / "03_column_role_manifest.json"

    if not pack_path.exists():
        raise FileNotFoundError(f"Profiling pack not found: {pack_path}")
    if not issues_path.exists():
        raise FileNotFoundError(f"Pre-existing issues not found: {issues_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Column role manifest not found: {manifest_path}")

    pack = json.loads(pack_path.read_text())
    issues = json.loads(issues_path.read_text())
    manifest = json.loads(manifest_path.read_text())

    builder = RuleCatalogBuilder(pack=pack, issues=issues, manifest=manifest, seed=seed)
    catalog_dict = builder.build()

    catalog_out = run_dir / "04_rule_catalog_L0.json"
    catalog_out.write_text(json.dumps(catalog_dict, indent=2))

    return catalog_dict


def load_catalog(run_dir: Path) -> dict | None:
    """Load existing catalog from run_dir, or return None if not yet built."""
    path = run_dir / "04_rule_catalog_L0.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())
