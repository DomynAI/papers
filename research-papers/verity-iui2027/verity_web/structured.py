# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""The five structured fields: columns, operator, direction, threshold, negation.

The paper's argument is that plausible prose can hide exactly these five things,
so the inspection surface displays them as separate fields rather than trusting
the natural-language statement. The pipeline does not store them — it stores a
``formal_predicate`` string and a signal record — so they are derived here.

**Nothing is guessed.** A field that cannot be read off the predicate is ``None``
and renders as an em dash, not as a plausible default. That distinction is
load-bearing: a confident-looking "=" that was never in the predicate would be
the formalization gap the interface exists to expose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Families whose candidates carry a direction (LHS determines RHS).
RELATIONAL_FAMILIES = frozenset({"FD", "AFD", "PFD", "DC", "CFD"})

FIELD_ORDER = ("columns", "operator", "direction", "threshold", "negation")

# Longest first: `>=` must win over `>`, `IS NOT NULL` over `IS NULL`.
_OPERATORS: tuple[tuple[str, str], ...] = (
    (r"\bIS\s+NOT\s+NULL\b", "IS NOT NULL"),
    (r"\bIS\s+NULL\b", "IS NULL"),
    (r"\bNOT\s+BETWEEN\b", "NOT BETWEEN"),
    (r"\bBETWEEN\b", "BETWEEN"),
    (r"\bNOT\s+IN\b", "NOT IN"),
    (r"\bNOT\s+LIKE\b", "NOT LIKE"),
    (r"\bIN\b", "IN"),
    (r"\bLIKE\b", "LIKE"),
    (r"\bREGEXP_MATCHES\b|\bREGEXP\b", "REGEXP"),
    (r"<=", "<="),
    (r">=", ">="),
    (r"<>", "<>"),
    (r"!=", "!="),
    (r"->|→", "→"),
    (r"<", "<"),
    (r">", ">"),
    (r"=", "="),
)

_NEGATION = re.compile(r"\bNOT\b|<>|!=", re.IGNORECASE)
_BETWEEN = re.compile(r"\bBETWEEN\s+(-?[\d.]+)\s+AND\s+(-?[\d.]+)", re.IGNORECASE)
_COMPARISON = re.compile(r"(?:<=|>=|<>|!=|<|>|=)\s*(-?\d+(?:\.\d+)?)")
_IN_LIST = re.compile(r"\bIN\s*\(([^)]*)\)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_COUNT_CMP = re.compile(r"COUNT\s*\([^)]*\)\s*(?:<=|>=|<|>|=)\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_GUARD = re.compile(r"\bWHERE\s+(.+)$", re.IGNORECASE)
_CASE_WHEN = re.compile(r"\bCASE\s+WHEN\s+(.+?)\s+THEN\b", re.IGNORECASE)


@dataclass
class StructuredForm:
    """The five fields plus scope. ``None`` means "not recorded", never "default"."""

    columns: str | None = None
    operator: str | None = None
    direction: str | None = None
    threshold: str | None = None
    negation: str | None = None
    scope: str | None = None

    def as_pairs(self) -> list[tuple[str, str | None]]:
        """The fields as (name, value) pairs, in display order."""
        return [(key, getattr(self, key)) for key in FIELD_ORDER]

    def to_dict(self) -> dict:
        """The fields as a dictionary."""
        return {
            "columns": self.columns,
            "operator": self.operator,
            "direction": self.direction,
            "threshold": self.threshold,
            "negation": self.negation,
            "scope": self.scope,
        }


def _operator(predicate: str) -> str | None:
    """The predicate's governing comparison, as written."""
    best: tuple[int, str] | None = None
    for pattern, label in _OPERATORS:
        match = re.search(pattern, predicate, re.IGNORECASE)
        if match is None:
            continue
        # Earliest match in the text wins; ties break toward the longer operator,
        # which is why _OPERATORS is ordered longest-first.
        if best is None or match.start() < best[0]:
            best = (match.start(), label)
    return best[1] if best else None


def _threshold(predicate: str) -> str | None:
    if (m := _BETWEEN.search(predicate)) is not None:
        return f"{m.group(1)} … {m.group(2)}"
    if (m := _COUNT_CMP.search(predicate)) is not None:
        return m.group(1)
    if (m := _IN_LIST.search(predicate)) is not None:
        members = [p.strip() for p in m.group(1).split(",") if p.strip()]
        if not members:
            return None
        if len(members) <= 3:
            return ", ".join(members)
        return f"{', '.join(members[:3])} +{len(members) - 3} more"
    numbers = _COMPARISON.findall(predicate)
    if numbers:
        # Every bound, not the first two: the displayed field has to match what an
        # edit of that field is required to supply.
        return " … ".join(numbers)
    return None


def _negation(predicate: str) -> str | None:
    if not predicate.strip():
        return None
    return "present" if _NEGATION.search(predicate) else "absent"


def _direction(family: str, signal: dict | None, columns: list[str]) -> str | None:
    """``lhs → rhs`` for dependency families, from the mined signal record."""
    if str(family).upper() not in RELATIONAL_FAMILIES:
        return None
    if not signal:
        return None
    lhs = [str(c) for c in (signal.get("lhs") or [])]
    rhs = str(signal.get("rhs") or "")
    if not lhs or not rhs:
        return None
    return f"{' + '.join(lhs)} → {rhs}"


def _scope(predicate: str) -> str | None:
    """The guard that limits where the rule applies, if the predicate states one."""
    if not predicate.strip():
        return None
    if (m := _GUARD.search(predicate)) is not None:
        return _shorten(m.group(1))
    if (m := _CASE_WHEN.search(predicate)) is not None:
        return _shorten(m.group(1))
    # An `X IS NULL OR <check>` prologue is the common way these predicates
    # exempt missing values; report it rather than claim "every row".
    if re.search(r"\bIS\s+NULL\s+OR\b", predicate, re.IGNORECASE):
        return "rows where the value is present"
    return "every row"


def _shorten(text: str, limit: int = 48) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def parse(entry: dict, signal: dict | None = None) -> StructuredForm:
    """Structured form of one candidate."""
    predicate = str(entry.get("formal_predicate") or "")
    columns = [str(c) for c in (entry.get("columns") or [])]
    family = str(entry.get("family") or entry.get("signal_source") or "")
    return StructuredForm(
        columns=", ".join(columns) or None,
        operator=_operator(predicate),
        direction=_direction(family, signal, columns),
        threshold=_threshold(predicate),
        negation=_negation(predicate),
        scope=_scope(predicate),
    )


def parse_predicate_only(predicate: str, *, base: StructuredForm | None = None) -> StructuredForm:
    """Re-derive the fields a predicate edit can change, keeping columns/direction.

    Used by the authoring loop: editing the predicate text must move operator,
    threshold, negation and scope, but the candidate's columns and mined
    direction are properties of the signal, not of the predicate string.
    """
    return StructuredForm(
        columns=base.columns if base else None,
        operator=_operator(predicate),
        direction=base.direction if base else None,
        threshold=_threshold(predicate),
        negation=_negation(predicate),
        scope=_scope(predicate),
    )


#: Fields a substitution can move on its own. Everything else describes the shape
#: of the predicate rather than a value inside it, so it can only change when the
#: predicate does — and the interface must not offer a control that always refuses.
SETTABLE_FIELDS = ("operator", "threshold")


def apply_field_edit(predicate: str, field: str, value: str) -> tuple[str, str]:
    """Rewrite *predicate* so an edited structured field actually takes effect.

    Returns ``(new_predicate, error)``. The predicate is the only executable form,
    so a field edit must move it or be refused — a field showing ``55`` while the
    engine runs ``<= 60`` is the formalization gap this interface exists to close.

    Only unambiguous substitutions are performed. Anything structural (columns,
    scope, introducing a negation) is refused with a message pointing the reviewer
    at the predicate itself, which they can always edit directly.
    """
    predicate = str(predicate or "")
    value = " ".join(str(value or "").split())
    current = parse_predicate_only(predicate)

    if field == "threshold":
        if not value:
            return predicate, "Clear the threshold by editing the predicate directly."
        if (m := _BETWEEN.search(predicate)) is not None:
            parts = [p.strip() for p in re.split(r"…|\.\.\.|,", value) if p.strip()]
            if len(parts) != 2:
                return predicate, "This predicate has two bounds — give them as 'low … high'."
            return (predicate[: m.start()] + f"BETWEEN {parts[0]} AND {parts[1]}" + predicate[m.end() :]), ""
        old = current.threshold
        if old is None:
            return predicate, "No numeric threshold to replace — edit the predicate directly."

        wanted = [p.strip() for p in re.split(r"…|\.\.\.|,", value) if p.strip()]
        if any(not _NUMBER.fullmatch(w) for w in wanted):
            return predicate, "A threshold must be a number, or 'low … high' for a bounded rule."

        # A two-sided bound like `bmi >= 0 AND bmi <= 70` reads as one field, so it
        # is edited as one field: substitute the comparison literals in order.
        existing = _COMPARISON.finditer(predicate)
        spans = [(m.start(1), m.end(1)) for m in existing]
        if len(wanted) != len(spans):
            plural = "one bound" if len(spans) == 1 else f"{len(spans)} bounds"
            return predicate, f"This predicate has {plural} — give {plural} as a value."
        out = predicate
        for (start, end), replacement in zip(reversed(spans), reversed(wanted)):
            out = out[:start] + replacement + out[end:]
        return out, ""

    if field == "operator":
        old = current.operator
        if old is None:
            return predicate, "No operator to replace — edit the predicate directly."
        allowed = {label for _, label in _OPERATORS}
        if value not in allowed:
            return predicate, f"'{value}' is not an operator this engine writes."
        pattern = next((p for p, label in _OPERATORS if label == old), None)
        if pattern is None:
            return predicate, "Could not locate the operator — edit the predicate directly."
        new_predicate, n = re.subn(pattern, value, predicate, count=1, flags=re.IGNORECASE)
        if not n:
            return predicate, "Could not locate the operator — edit the predicate directly."
        return new_predicate, ""

    if field in ("columns", "scope", "negation", "direction"):
        return predicate, (
            f"{field.capitalize()} is a property of the predicate's structure. "
            "Edit the predicate directly and this field will follow."
        )

    return predicate, f"Unknown field '{field}'."


def contested_fields(predicates: list[str]) -> set[str]:
    """Which of the five fields the repeated drafts did not agree on.

    Each draft proposed its own step-5 predicate. Parsing all of them and
    comparing field by field localises the disagreement — the reviewer repairs
    the field the drafts split on, not the whole rule.
    """
    forms = [parse_predicate_only(p) for p in predicates if str(p or "").strip()]
    if len(forms) < 2:
        return set()
    contested: set[str] = set()
    for key in ("operator", "threshold", "negation", "scope"):
        values = {getattr(f, key) for f in forms}
        if len(values) > 1:
            contested.add(key)
    return contested
