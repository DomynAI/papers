# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Deterministic NL templates for stream document generation.

All templates use explicit Python format specs with no locale-dependent
formatting, and iterate dictionaries in sorted key order where applicable.
"""

from __future__ import annotations

from typing import Any

_UNIT_OR_FORMAT: dict[str, str] = {
    "date": "ISO 8601",
    "datetime": "ISO 8601",
    "timestamp": "ISO 8601",
    "email": "RFC 5321",
    "url": "URL",
    "uuid": "UUID",
    "currency_code": "ISO 4217",
    "country_code": "ISO 3166",
    "postal_code": "postal code",
    "phone": "E.164",
    "integer_string": "integer string",
    "decimal_string": "decimal string",
    "probability_score": "probability [0, 1]",
    "latitude": "decimal degrees [-90, 90]",
    "longitude": "decimal degrees [-180, 180]",
}


def inferred_unit_or_format(semantic_type: str) -> str | None:
    """Return the unit or format hint for a semantic type, or None if there is none."""
    return _UNIT_OR_FORMAT.get(semantic_type)


def _evidence_phrase(evidence: dict[str, Any]) -> str:
    priority = evidence.get("priority_winner", "")
    if priority == "pattern":
        pat = evidence.get("pattern_match") or {}
        rate = pat.get("match_rate")
        if rate is not None:
            return f"pattern matching ({rate:.0%} match rate)"
        return "pattern matching"
    if priority == "cardinality":
        return "cardinality analysis"
    if priority == "name":
        nm = evidence.get("name_match") or {}
        token = nm.get("token", "")
        return f"column name heuristic ('{token}')" if token else "column name heuristic"
    if priority == "distribution":
        return "distributional analysis"
    return "heuristic analysis"


def column_description(
    col_name: str,
    semantic_type: str,
    confidence: float,
    evidence: dict[str, Any],
    null_rate: float,
    distributional: dict[str, Any],
) -> str:
    """Return a template-generated description for a column in Stream 2."""
    if semantic_type == "currency_code":
        return "Three-letter ISO 4217 currency code."

    if semantic_type == "date":
        pat = evidence.get("pattern_match") or {}
        if pat.get("match_rate", 0.0) >= 0.95:
            return "ISO 8601 calendar date."

    if semantic_type in ("low_cardinality_categorical", "categorical"):
        cat = distributional.get("categorical") or {}
        top_k = cat.get("top_k") or []
        n_vals = len(top_k)
        top3 = [str(item["value"]) for item in top_k[:3]]
        top3_csv = ", ".join(top3)
        if top_k:
            return f"Categorical with {n_vals} observed values. Top: {top3_csv}."

    # Default template
    numeric = distributional.get("numeric") or {}
    string_shape = distributional.get("string_shape") or {}
    categorical = distributional.get("categorical") or {}

    p1 = numeric.get("p1")
    p99 = numeric.get("p99")
    vmin = numeric.get("min")
    vmax = numeric.get("max")

    if p1 is not None:
        range_low = f"{p1:.4g}"
    elif vmin is not None:
        range_low = f"{vmin:.4g}"
    else:
        range_low = "N/A"

    if p99 is not None:
        range_high = f"{p99:.4g}"
    elif vmax is not None:
        range_high = f"{vmax:.4g}"
    else:
        range_high = "N/A"

    # For string columns without numeric dist, try categorical range
    if range_low == "N/A" and categorical.get("top_k"):
        top_k = categorical["top_k"]
        vals = sorted(str(item["value"]) for item in top_k if item.get("value") is not None)
        if vals:
            range_low = vals[0]
            range_high = vals[-1]

    type_label = semantic_type.replace("_", " ")
    evidence_str = _evidence_phrase(evidence)

    return (
        f"Column {col_name} appears to be a {type_label} "
        f"(confidence {confidence:.2f}) based on {evidence_str}. "
        f"Observed range: {range_low} to {range_high}. "
        f"Null rate {null_rate:.2%}."
    )


def plausible_value_range(
    semantic_type: str,
    distributional: dict[str, Any],
) -> dict[str, Any] | None:
    """Return {min, max} from distributional data, or None if not applicable."""
    numeric = distributional.get("numeric") or {}
    if numeric:
        vmin = numeric.get("min")
        vmax = numeric.get("max")
        if vmin is not None and vmax is not None:
            return {"min": vmin, "max": vmax}

    categorical = distributional.get("categorical") or {}
    top_k = categorical.get("top_k") or []
    if top_k:
        vals = sorted(str(item["value"]) for item in top_k if item.get("value") is not None)
        if vals:
            return {"min": vals[0], "max": vals[-1]}

    return None
