# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Taxonomy: the two-axis model of severity and lane.

Severity: what the execution engine enforces (ENFORCE / MONITOR).
Lane:     what the human reads first (CONFIRMED / NEEDS_JUDGMENT / SUPPRESSED).

Every rule also carries ``rule_type``. A rule set to MONITOR in review, as invalid
or vacuous, keeps its original ``rule_type``, so ``rule_type`` and
``(severity, severity_reason)`` can disagree. This module is the single source of
truth for both axes.
"""

from __future__ import annotations

from typing import Literal

Severity = Literal["ENFORCE", "MONITOR"]
Lane = Literal["CONFIRMED", "NEEDS_JUDGMENT", "SUPPRESSED"]

# Severity: maps rule_type -> (severity, severity_reason)

_SEVERITY_MAP: dict[str, tuple[str, str]] = {
    "HARD_CONSTRAINT": ("ENFORCE", ""),
    "SOFT_EXPECTATION": ("MONITOR", ""),
    "DOMAIN_ANOMALY_FLAG": ("MONITOR", "range_anomaly"),
    "CONJECTURED": ("MONITOR", "conjectured"),
}


def severity_of(rule_type: str, *, range_correction: bool = False) -> tuple[str, str]:
    """Return ``(severity, severity_reason)`` for the given ``rule_type``."""
    return _SEVERITY_MAP.get(rule_type, ("MONITOR", "conjectured"))


# Inverse map: (severity, severity_reason) -> original rule_type.
# Keeps the rule_type <-> (severity, severity_reason) round trip lossless.
_LEGACY_MAP: dict[tuple[str, str], str] = {
    ("ENFORCE", ""): "HARD_CONSTRAINT",
    ("MONITOR", ""): "SOFT_EXPECTATION",
    ("MONITOR", "range_anomaly"): "DOMAIN_ANOMALY_FLAG",
    ("MONITOR", "conjectured"): "CONJECTURED",
}


def legacy_rule_type(
    severity: str,
    severity_reason: str,
    *,
    lane: str | None = None,
) -> str:
    """Reconstruct the original ``rule_type`` from ``(severity, severity_reason)``.

    ``lane`` is accepted for forward-compatibility but unused here.
    Falls back to ``SOFT_EXPECTATION`` for any unknown combination.
    """
    return _LEGACY_MAP.get((severity, severity_reason), "SOFT_EXPECTATION")


# Display family — human-facing collapse of internal signal_type
# (internal signal_type is NEVER changed; only the display label collapses)

_DISPLAY_FAMILY: dict[str, str] = {
    "FD": "Dependency",
    "AFD": "Dependency",
    "PFD": "Dependency",
    "DC": "Dependency",
    "CFD": "Dependency",
    "IND": "Reference",
    "REFERENTIAL": "Reference",
    "COMPLETENESS": "Completeness",
    "FORMAT": "Format",
    "RANGE": "Range",
    "RANGE_AUDIT": "Range",
    "ORDERING": "Ordering",
    "UNIQUENESS": "Uniqueness",
    "CARDINALITY": "Uniqueness",
}


def display_family(signal_type: str) -> str:
    """Map an internal ``signal_type`` to a human-facing family label.

    Unknown types fall back to a title-cased version of the signal_type string
    so nothing is silently dropped.
    """
    key = str(signal_type).upper()
    return _DISPLAY_FAMILY.get(key, key.title())


_LOW_AGREEMENT_THRESHOLD = 0.6


def severity_for_review(rule_type: str, validity: str, vacuity: str) -> tuple[str, str]:
    """Severity for a review entry, damped by validity and vacuity.

    Vacuous or invalid rules are demoted to MONITOR regardless of rule_type.
    Non-suppressed rules keep their base severity so legacy_rule_type round-trips intact.
    """
    if vacuity in ("vacuous_in_snapshot", "tautological"):
        return "MONITOR", "vacuous"
    if validity == "invalid":
        return "MONITOR", "invalid"
    return severity_of(rule_type)


def derive_lane(
    *,
    rule_type: str,
    validity: str = "valid",
    vacuity: str = "fires_normally",
    utility: str = "high",
    agreement_overall: float = 1.0,
    corrected: bool = False,
    non_executable: bool = False,
    subsumed: bool = False,
) -> str:
    """Compute the human-review lane from signals already on the rule/review.

    With the defaults (no validity or vacuity signal), everything that is not
    CONJECTURED lands in CONFIRMED.

    Priority (highest → lowest):

    1. SUPPRESSED: vacuous, invalid, subsumed or non-executable.
    2. NEEDS_JUDGMENT: uncertain, no utility, corrected, low agreement, or CONJECTURED.
    3. CONFIRMED: everything else.
    """
    if non_executable or subsumed:
        return "SUPPRESSED"
    if validity == "invalid":
        return "SUPPRESSED"
    if vacuity in ("vacuous_in_snapshot", "tautological"):
        return "SUPPRESSED"

    if rule_type == "CONJECTURED":
        return "NEEDS_JUDGMENT"
    if validity == "uncertain":
        return "NEEDS_JUDGMENT"
    if utility == "none":
        return "NEEDS_JUDGMENT"
    if corrected:
        return "NEEDS_JUDGMENT"
    if float(agreement_overall) < _LOW_AGREEMENT_THRESHOLD:
        return "NEEDS_JUDGMENT"

    return "CONFIRMED"


def assign_lane(entry: dict) -> str:
    """Return the lane for a review entry dict.

    Reads ``entry["lane"]`` when already computed by ``assemble_entry``; otherwise
    derives it from the entry's review fields via ``derive_lane``.  Pure, no I/O.
    """
    lane = str(entry.get("lane") or "")
    if lane in ("CONFIRMED", "NEEDS_JUDGMENT", "SUPPRESSED"):
        return lane
    return derive_lane(
        rule_type=str(entry.get("rule_type") or "CONJECTURED"),
        validity=str(entry.get("validity") or "valid"),
        vacuity=str(entry.get("vacuity") or "fires_normally"),
        utility=str(entry.get("utility") or "high"),
        agreement_overall=float(entry.get("agreement_overall") or 1.0),
        corrected=bool(entry.get("corrected")),
        non_executable=str(entry.get("lane_hint") or "") in {"documentation", "empty_predicate", "review_parse_failed"},
        subsumed=bool(entry.get("duplicate_of") or entry.get("subsumed_by")),
    )
