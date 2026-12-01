# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: signal collection.

Unify the two heterogeneous upstream catalogs into one deterministically ordered,
de-duplicated ``list[Signal]`` (the shape from `schemas.py`):

- L1 relationships sub-tree in ``01_profiling_pack.json``
  (``tables[tid].relationships.{functional_dependencies, probabilistic_dependencies,
  denial_constraints, conditional_dependencies, ordering_pairs}``), and
- L0 rules in ``04_rule_catalog_L0.json``.

Two contracts later steps depend on are established here:

- **Per-signal ``rhs`` tagging** so the Tab-CoT L0-cross-check cache (``tabcot.py``) can key on
  ``(table, rhs)``.
- **L0-before-L1 ordering** so ``tabcot.py`` processes L0 signals first and populates
  that cache before any L1-FD signal needs to read it.

``subsumed_by`` rules are dropped as dominated duplicates.

The function is pure: no IO, no clock, no RNG. ``signal_id`` is a content hash,
so the same dataset always yields the same ids (for the resumable replay cache).
"""

from __future__ import annotations

import hashlib
import logging
import re

from verity_builder.level2.schemas import Level2Config, Signal

logger = logging.getLogger(__name__)

# L0 rule_family -> Signal.signal_type. Identity for the statistical families;
# anything not listed (e.g. FUNCTIONAL_DEPENDENCY, which is L1 territory) is
# skipped with a logged note rather than guessed into RANGE.
_L0_FAMILY_TO_SIGNAL_TYPE: dict[str, str] = {
    "RANGE": "RANGE",
    "ORDERING": "ORDERING",
    "COMPLETENESS": "COMPLETENESS",
    "FORMAT": "FORMAT",
    "UNIQUENESS": "UNIQUENESS",
    "REFERENTIAL": "REFERENTIAL",
    "CARDINALITY": "CARDINALITY",
}

# L0 families whose signal carries a determinant (so lhs is non-empty).
_L0_RELATIONAL_FAMILIES = frozenset({"ORDERING", "REFERENTIAL"})

_SOURCE_RANK = {"L0": 0, "L1": 1}

# Pull `t.col` / `s.col` style column references out of DC predicate atoms.
_PREDICATE_COL_RE = re.compile(r"\b[a-zA-Z_]\w*\.(\w+)")


def collect_signals(
    profiling_pack: dict,
    l0_catalog: dict,
    config: Level2Config,
) -> list[Signal]:
    """Unify L1 relationship signals and L0 catalog rules into one ordered, de-duplicated list.

    L0 signals come first, and the list is capped at ``config.max_signals``.
    """
    l0 = _l0_signals(l0_catalog or {})
    l1 = _l1_signals(profiling_pack or {})

    # Concatenate L0 THEN L1, then de-duplicate across the whole set.
    deduped = _dedup(l0 + l1)

    # Sort each source block independently and concatenate so that *all* L0
    # signals precede *all* L1 signals globally (the cache contract), regardless
    # of table count, while the remaining sort terms make ordering deterministic.
    l0_block = sorted((s for s in deduped if s.source == "L0"), key=_sort_key)
    l1_block = sorted((s for s in deduped if s.source == "L1"), key=_sort_key)
    ordered = l0_block + l1_block

    return _apply_cap(ordered, config)


def _l0_signals(l0_catalog: dict) -> list[Signal]:
    out: list[Signal] = []
    for rule in l0_catalog.get("rules", []):
        if rule.get("subsumed_by") is not None:
            logger.debug(
                "collect_signals: skipping subsumed L0 rule %s (by %s)",
                rule.get("rule_id"),
                rule.get("subsumed_by"),
            )
            continue

        # Inclusion dependencies live under the REFERENTIAL family but are the
        # structural twin of the L1 IND signals (see _l1_inclusion_signals).
        # Route them through L1 only — exactly as FDs are L1-only — so a single
        # IND is never represented twice.
        if rule.get("rule_type") == "INCLUSION_DEPENDENCY":
            continue

        family = rule.get("rule_family")
        signal_type = _L0_FAMILY_TO_SIGNAL_TYPE.get(family)
        if signal_type is None:
            logger.info(
                "collect_signals: skipping L0 rule %s with unmapped family %r",
                rule.get("rule_id"),
                family,
            )
            continue

        table = rule.get("table", "")
        column = rule.get("column", "") or ""
        secondary = rule.get("secondary_column")

        if family in _L0_RELATIONAL_FAMILIES:
            determinant = secondary or rule.get("related_table")
            lhs = [determinant] if determinant else []
        else:
            lhs = []

        columns = [column] + ([secondary] if secondary else [])
        evidence = rule.get("evidence") or {}
        support = {
            "support_rate": None,
            "g1": None,
            "metric": rule.get("rule_type") or "L0",
            "metric_value": evidence.get("statistic"),
        }

        out.append(
            Signal(
                signal_id=_signal_id("L0", signal_type, table, lhs, column, []),
                source="L0",
                signal_type=signal_type,  # pyright: ignore[reportArgumentType]
                table=table,
                lhs=lhs,
                rhs=column,
                predicates=[],
                signal_text=rule.get("natural_language", ""),
                support=support,
                columns=columns,
                l0_rule_id=rule.get("rule_id"),
                l1_ref=None,
            )
        )
    return out


def _l1_signals(profiling_pack: dict) -> list[Signal]:
    out: list[Signal] = []
    tables = profiling_pack.get("tables", {})
    for tid in sorted(tables):
        rel = (tables[tid] or {}).get("relationships") or {}
        out.extend(_l1_fd_signals(tid, rel))
        out.extend(_l1_pfd_signals(tid, rel))
        out.extend(_l1_dc_signals(tid, rel))
        out.extend(_l1_cfd_signals(tid, rel))
        out.extend(_l1_ordering_signals(tid, rel))
        out.extend(_l1_inclusion_signals(tid, rel))
    return out


def _l1_inclusion_signals(table: str, relationships: dict) -> list[Signal]:
    """Cross-table inclusion dependencies → ``IND`` signals.

    ``table`` is the dependent ("from") side; the reference is encoded in the
    predicate so the cross-table target survives into Level 2. ``rhs`` is left
    None (the constraint spans tables, so it never keys the single-table
    ``(table, rhs)`` cross-check cache).
    """
    out: list[Signal] = []
    for entry in relationships.get("inclusion_dependencies", []):
        from_col = entry.get("from_col")
        to_table = entry.get("to_table")
        to_col = entry.get("to_col")
        if not from_col or not to_table or not to_col:
            continue
        predicates = [f"{from_col} ⊆ {to_table}.{to_col}"]
        support = {
            "support_rate": entry.get("coverage"),
            "g1": entry.get("error"),
            "metric": "containment",
            "metric_value": entry.get("coverage"),
        }
        out.append(
            Signal(
                signal_id=_signal_id("L1", "IND", table, [from_col], None, predicates),
                source="L1",
                signal_type="IND",
                table=table,
                lhs=[from_col],
                rhs=None,
                predicates=predicates,
                signal_text=(f"Every value of `{from_col}` is contained in `{to_table}.{to_col}`"),
                support=support,
                columns=[from_col],
                l0_rule_id=None,
                l1_ref=entry,
            )
        )
    return out


def _l1_fd_signals(table: str, relationships: dict) -> list[Signal]:
    out: list[Signal] = []
    for entry in relationships.get("functional_dependencies", []):
        lhs = list(entry.get("lhs", []))
        rhs = entry.get("rhs")
        metric = entry.get("metric")
        metric_value = entry.get("metric_value")
        is_exact = metric == "exact" or entry.get("tag") == "deterministic"
        signal_type = "FD" if is_exact else "AFD"
        support = {
            "support_rate": entry.get("support_rate"),
            "g1": metric_value if metric == "g1" else None,
            "metric": metric,
            "metric_value": metric_value,
        }
        out.append(
            Signal(
                signal_id=_signal_id("L1", signal_type, table, lhs, rhs, []),
                source="L1",
                signal_type=signal_type,
                table=table,
                lhs=lhs,
                rhs=rhs,
                predicates=[],
                signal_text=entry.get("nl_description", ""),
                support=support,
                columns=lhs + ([rhs] if rhs else []),
                l0_rule_id=None,
                l1_ref=entry,
                trivial_reason=str(entry.get("trivial_reason") or ""),
                suppressed=bool(entry.get("suppressed", False)),
                subsumed_by=str(entry.get("subsumed_by") or ""),
                reciprocal_of=str(entry.get("reciprocal_of") or ""),
                bijection_note=str(entry.get("bijection_note") or ""),
            )
        )
    return out


def _l1_pfd_signals(table: str, relationships: dict) -> list[Signal]:
    out: list[Signal] = []
    for entry in relationships.get("probabilistic_dependencies", []):
        lhs = list(entry.get("lhs", []))
        rhs = entry.get("rhs")
        support = {
            "support_rate": entry.get("support_rate"),
            "g1": None,
            "metric": entry.get("metric", "per_value"),
            "metric_value": entry.get("metric_value"),
        }
        out.append(
            Signal(
                signal_id=_signal_id("L1", "PFD", table, lhs, rhs, []),
                source="L1",
                signal_type="PFD",
                table=table,
                lhs=lhs,
                rhs=rhs,
                predicates=[],
                signal_text=entry.get("nl_description", ""),
                support=support,
                columns=lhs + ([rhs] if rhs else []),
                l0_rule_id=None,
                l1_ref=entry,
                trivial_reason=str(entry.get("trivial_reason") or ""),
                suppressed=bool(entry.get("suppressed", False)),
                subsumed_by=str(entry.get("subsumed_by") or ""),
            )
        )
    return out


def _l1_dc_signals(table: str, relationships: dict) -> list[Signal]:
    out: list[Signal] = []
    for entry in relationships.get("denial_constraints", []):
        predicates = list(entry.get("predicates", []))
        if not predicates and entry.get("predicate_repr"):
            predicates = [entry["predicate_repr"]]
        columns = _columns_from_predicates(predicates)
        support = {
            "support_rate": entry.get("support_rate"),
            "g1": entry.get("metric_value") if entry.get("metric") == "g1" else None,
            "metric": entry.get("metric"),
            "metric_value": entry.get("metric_value"),
        }
        out.append(
            Signal(
                signal_id=_signal_id("L1", "DC", table, [], None, predicates),
                source="L1",
                signal_type="DC",
                table=table,
                lhs=[],
                rhs=None,  # DC signals never hit the (table, rhs) cache
                predicates=predicates,
                signal_text=entry.get("nl_description", ""),
                support=support,
                columns=columns,
                l0_rule_id=None,
                l1_ref=entry,
            )
        )
    return out


def _l1_cfd_signals(table: str, relationships: dict) -> list[Signal]:
    out: list[Signal] = []
    for entry in relationships.get("conditional_dependencies", []):
        lhs = list(entry.get("lhs", []))
        rhs = entry.get("rhs")
        condition = entry.get("condition") or {}
        predicates: list[str] = []
        cond_col = condition.get("column")
        if cond_col is not None:
            op = condition.get("op", "=")
            value = condition.get("value")
            predicates = [f"{cond_col} {op} {value!r}"]
        support = {
            "support_rate": entry.get("support_rate"),
            "g1": None,
            "metric": entry.get("metric"),
            "metric_value": entry.get("metric_value"),
        }
        columns = lhs + ([rhs] if rhs else []) + ([cond_col] if cond_col else [])
        out.append(
            Signal(
                signal_id=_signal_id("L1", "CFD", table, lhs, rhs, predicates),
                source="L1",
                signal_type="CFD",
                table=table,
                lhs=lhs,
                rhs=rhs,
                predicates=predicates,
                signal_text=entry.get("nl_description", ""),
                support=support,
                columns=columns,
                l0_rule_id=None,
                l1_ref=entry,
                trivial_reason=str(entry.get("trivial_reason") or ""),
                suppressed=bool(entry.get("suppressed", False)),
                subsumed_by=str(entry.get("subsumed_by") or ""),
            )
        )
    return out


def _l1_ordering_signals(table: str, relationships: dict) -> list[Signal]:
    out: list[Signal] = []
    for entry in relationships.get("ordering_pairs", []):
        col_a = entry.get("col_a")
        col_b = entry.get("col_b")
        direction = (entry.get("direction") or "").lower()
        op = ">=" if direction.startswith("desc") else "<="
        predicates = [f"t.{col_a} {op} t.{col_b}"]
        support = {
            "support_rate": entry.get("support_rate"),
            "g1": None,
            "metric": "ordering",
            "metric_value": entry.get("support_rate"),
        }
        out.append(
            Signal(
                signal_id=_signal_id("L1", "ORDERING", table, [col_a] if col_a else [], col_b, predicates),
                source="L1",
                signal_type="ORDERING",
                table=table,
                lhs=[col_a] if col_a else [],
                rhs=col_b,
                predicates=predicates,
                signal_text=entry.get("nl_description", "") or f"`{col_a}` {op} `{col_b}`",
                support=support,
                columns=[c for c in (col_a, col_b) if c],
                l0_rule_id=None,
                l1_ref=entry,
            )
        )
    return out


def _signal_id(
    source: str,
    signal_type: str,
    table: str,
    lhs: list[str],
    rhs: str | None,
    predicates: list[str],
) -> str:
    """Content-addressed, order-independent id. Stable across runs/machines."""
    payload = "|".join(sorted(lhs)) + ">" + (rhs or "") + "|" + "|".join(sorted(predicates))
    digest = hashlib.sha1(payload.encode()).hexdigest()[:10]
    return f"{source}-{signal_type}-{table}-{digest}"


def _dedup_key(sig: Signal) -> tuple:
    return (
        sig.table,
        sig.signal_type,
        tuple(sorted(sig.lhs)),
        sig.rhs,
        tuple(sorted(sig.predicates)),
    )


def _sort_key(sig: Signal) -> tuple:
    return (
        sig.table,
        _SOURCE_RANK[sig.source],
        sig.signal_type,
        tuple(sorted(sig.lhs)),
        sig.rhs or "",
        tuple(sorted(sig.predicates)),
    )


def _support_rank(sig: Signal) -> float:
    """Return the sort key for support strength; higher is stronger.

    A missing support_rate sorts below any real value, so a record that carries
    support always wins a dedup collision over one without.
    """
    rate = (sig.support or {}).get("support_rate")
    return rate if isinstance(rate, (int, float)) else float("-inf")


def _dedup(signals: list[Signal]) -> list[Signal]:
    """Keep one signal per ``_dedup_key``.

    On collision keep the higher-support record (ties keep the first seen). Logs every dropped twin. Identical L0/L1
    signals on the same ``(table, rhs)`` are *not* collapsed — their dedup keys
    differ by ``signal_type`` — so the Tab-CoT cache reuse stays intact.
    """
    kept: dict[tuple, int] = {}
    result: list[Signal] = []
    for sig in signals:
        key = _dedup_key(sig)
        if key not in kept:
            kept[key] = len(result)
            result.append(sig)
            continue
        idx = kept[key]
        incumbent = result[idx]
        if _support_rank(sig) > _support_rank(incumbent):
            logger.info(
                "collect_signals: dedup dropped %s (kept higher-support %s)",
                incumbent.signal_id,
                sig.signal_id,
            )
            result[idx] = sig
        else:
            logger.info(
                "collect_signals: dedup dropped %s (kept %s)",
                sig.signal_id,
                incumbent.signal_id,
            )
    return result


def _apply_cap(ordered: list[Signal], config: Level2Config) -> list[Signal]:
    cap = config.max_signals
    if len(ordered) <= cap:
        return ordered

    dropped = len(ordered) - cap
    capped = ordered[:cap]
    logger.warning("collect_signals: capped %d -> %d (dropped %d)", len(ordered), cap, dropped)
    # Prominent warning when the cap disables L1 synthesis entirely (L0 alone
    # already meets/exceeds the budget, so the prefix keeps no L1 signals).
    if not any(s.source == "L1" for s in capped) and any(s.source == "L1" for s in ordered):
        logger.warning(
            "collect_signals: max_signals=%d <= L0 count; ALL L1 signals dropped (L1 synthesis disabled for this run)",
            cap,
        )
    return capped


def _columns_from_predicates(predicates: list[str]) -> list[str]:
    """Extract `t.col` / `s.col` column references from DC predicate atoms.

    Keeps first-seen order and drops duplicates.
    """
    seen: list[str] = []
    for atom in predicates:
        for col in _PREDICATE_COL_RE.findall(atom):
            if col not in seen:
                seen.append(col)
    return seen
