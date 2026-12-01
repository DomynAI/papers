# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""The five-filter pipeline applied to every Level 1 candidate.

Raw multi-column discovery over-produces: most candidates are trivial,
key-implied, redundant with Level 0, or single-semantic-type noise. The pipeline
is what makes Level 1's output defensible: every survivor is non-redundant with
Level 0, non-trivial, high-support, role-diverse, and carries a dual (formal +
natural-language) representation. Filters run in order; each records its drops.

Filter 3 stands in for running discovery on masked data: masking only exists
after Stage 2, and Level 1 runs in Stage 1.4, so a ≥ support_min support
gate on the raw non-null rows separates rules from coincidence
(recorded as ``level1_meta.ran_on == "raw"``).

Per-family support semantics for Filter 3:
  * FD / AFD: row-determination support, recomputed on the raw frame.
  * DC:       1 - g1 (already on the rule).
  * CFD:      the *slice* support (already on the rule); the unconditional
              support is low by construction and is not the rule's claim.
  * PFD:      the PerValue score is the rule's support measure and was already
              gated at ``pfd_per_value_min`` in ``pfd.py``; applying a per-tuple
              row-support gate would erroneously erase the entire per-value
              family, so PFD passes through this filter.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from verity_builder.profiling.relationship import _compute_fd

from .nl import fill_dual_representation
from .router import ColumnTypeRouter
from .schemas import Level1Config, Level1Rule

if TYPE_CHECKING:
    from collections.abc import Iterable

# Same contradiction logic as dc.py: disjoint relation sets ⇒ tautological DC.
_REL_SET = {
    "<": {"L"},
    "<=": {"L", "E"},
    ">": {"G"},
    ">=": {"G", "E"},
    "=": {"E"},
    "!=": {"L", "G"},
}
_ATOM_RE = re.compile(r"\s*(t'?)\.(.+?)\s*(>=|<=|!=|<|>|=)\s*(t'?)\.(.+?)\s*$")


def _fd_key(lhs: Iterable[str], rhs: str | None) -> tuple:
    return (tuple(sorted(lhs)), rhs)


# Filter 1 — subsumption against the Level 0 rule catalog


def _l0_fd_keys(catalog: dict | None) -> set:
    """Extract FD (lhs→rhs) keys from a Level 0 rule catalog, tolerant of shape.

    Accepts a list of rule dicts under ``rules`` (or the top level), each either
    with explicit ``lhs``/``rhs`` or an ``FD(a, b -> c)`` predicate string.
    """
    if not catalog:
        return set()
    items = catalog.get("rules", catalog) if isinstance(catalog, dict) else catalog
    if not isinstance(items, (list, tuple)):
        return set()
    keys: set = set()
    fd_re = re.compile(r"FD\s*\(\s*(.+?)\s*-+>\s*(.+?)\s*\)", re.IGNORECASE)
    for it in items:
        if not isinstance(it, dict):
            continue
        if "lhs" in it and "rhs" in it:
            lhs = it["lhs"] if isinstance(it["lhs"], list) else [it["lhs"]]
            keys.add(_fd_key(lhs, it["rhs"]))
            continue
        text = str(it.get("predicate") or it.get("predicate_repr") or "")
        m = fd_re.search(text)
        if m:
            lhs = [c.strip() for c in m.group(1).split(",") if c.strip()]
            keys.add(_fd_key(lhs, m.group(2).strip()))
    return keys


def _filter_subsumption(
    rules: list[Level1Rule], l0_keys: set[tuple[tuple[str, ...], str | None]]
) -> tuple[list[Level1Rule], int]:
    if not l0_keys:
        return list(rules), 0
    kept, dropped = [], 0
    for r in rules:
        if r.family in ("FD", "AFD", "PFD") and _fd_key(r.lhs, r.rhs) in l0_keys:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


# Filter 2 — trivial constraint removal


def _is_dc_tautology(predicates: list[str]) -> bool:
    by_pair: dict[tuple, set] = {}
    for atom in predicates:
        m = _ATOM_RE.match(atom)
        if not m:
            continue
        lt, lcol, op, rt, rcol = m.groups()
        rel = _REL_SET.get(op)
        if rel is None:
            continue
        pair = (lt, lcol, rt, rcol)
        prev = by_pair.get(pair)
        if prev is None:
            by_pair[pair] = set(rel)
        else:
            prev &= rel
            if not prev:
                return True
    return False


def _filter_trivial(
    rules: list[Level1Rule],
    candidate_keys: frozenset[frozenset[str]],
    fd_afd_keys: set[tuple[tuple[str, ...], str | None]],
    column_distinct: dict[str, int] | None = None,
) -> tuple[list[Level1Rule], int]:
    if column_distinct is None:
        column_distinct = {}
    kept, dropped = [], 0
    for r in rules:
        lhs_set = frozenset(r.lhs)
        # Hard structural drops
        if r.rhs is not None and r.rhs in lhs_set:
            dropped += 1
            continue
        if r.family in ("FD", "AFD", "PFD", "CFD") and any(k <= lhs_set for k in candidate_keys):
            dropped += 1
            continue
        if r.family == "DC" and _is_dc_tautology(r.predicates):
            dropped += 1
            continue
        # CFD whose condition column is functionally determined by the LHS
        if r.family == "CFD" and r.condition is not None and _fd_key(r.lhs, r.condition.column) in fd_afd_keys:
            dropped += 1
            continue
        # Constant-RHS/LHS vacuity suppression (suppress in place, never drop)
        # Default of 2 means "unknown → not constant" so we never suppress on missing data.
        if r.family in ("FD", "AFD", "PFD", "CFD"):
            if r.rhs is not None and column_distinct.get(r.rhs, 2) <= 1:
                r.trivial_reason = "constant_rhs"
                r.suppressed = True
            elif r.lhs and all(column_distinct.get(c, 2) <= 1 for c in r.lhs):
                r.trivial_reason = "constant_lhs"
                r.suppressed = True
        elif r.family == "DC":
            ref_cols = _referenced_columns(r)
            if ref_cols and all(column_distinct.get(c, 2) <= 1 for c in ref_cols):
                r.trivial_reason = "constant_lhs"
                r.suppressed = True
        kept.append(r)
    return kept, dropped


# Filter 3 — support filter (masking substitute)


def _filter_support(rules: list[Level1Rule], df: Any, config: Level1Config) -> tuple[list[Level1Rule], int]:
    kept, dropped = [], 0
    for r in rules:
        if r.family in ("FD", "AFD"):
            stats = _compute_fd(df, sorted(r.lhs), r.rhs)  # pyright: ignore[reportArgumentType]
            support = stats["support_rate"] if stats is not None else 0.0
            r.support_rate = round(float(support), 6)
            ok = support >= config.support_min
        elif r.family in ("DC", "CFD"):
            ok = r.support_rate >= config.support_min  # 1-g1 / slice support
        else:  # PFD: PerValue is its support, already gated in pfd.py
            ok = True
        if ok:
            kept.append(r)
        else:
            dropped += 1
    return kept, dropped


# Filter 4 — interestingness (role diversity)


def _referenced_columns(rule: Level1Rule) -> set:
    cols = set(rule.lhs)
    if rule.rhs:
        cols.add(rule.rhs)
    if rule.condition is not None:
        cols.add(rule.condition.column)
    for atom in rule.predicates:
        m = _ATOM_RE.match(atom)
        if m:
            cols.add(m.group(2))
            cols.add(m.group(5))
    return cols


def _filter_interestingness(rules: list[Level1Rule], router: ColumnTypeRouter) -> tuple[list[Level1Rule], int]:
    info = {c.name: c for c in router.columns()}

    def group_of(name: str) -> str:
        c = info.get(name)
        if c is None:
            return name
        return c.semantic_type if c.semantic_type else f"{c.type_class}|{c.physical_dtype}"

    kept, dropped = [], 0
    for r in rules:
        cols = [c for c in _referenced_columns(r) if c in info]
        if not cols:
            kept.append(r)
            continue
        types = {info[c].type_class for c in cols}
        groups = {group_of(c) for c in cols}
        all_low_cat = all(info[c].type_class == "categorical" and info[c].cardinality_class == "low" for c in cols)
        # Drop only the uninformative case: every column a low-cardinality
        # categorical in one semantic group (e.g. flag_a → flag_b). Cross-type
        # or higher-cardinality rules (category → amount, zip → city) survive.
        if len(types) == 1 and len(groups) == 1 and all_low_cat:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


# Filter 5a — reciprocal pairs (A→B ∧ B→A = bijection; keep one canonical direction)


def _id_rank(col: str, info: dict[str, Any]) -> tuple[int, str]:
    """Lower rank = more identifier-like → preferred as the canonical determinant."""
    c = info.get(col)
    if c is None:
        return (3, col)
    if getattr(c, "is_candidate_pk", False):
        return (0, col)
    if getattr(c, "semantic_type", None) in {"uuid", "id", "code"}:
        return (1, col)
    if getattr(c, "cardinality_class", None) == "high":
        return (2, col)
    return (3, col)


def _filter_reciprocal(rules: list[Level1Rule], router: ColumnTypeRouter) -> tuple[list[Level1Rule], int]:
    """Detect single-column FD/AFD pairs (A→B, B→A) and suppress the mirror direction.

    For each unordered column pair {A, B} that has both directions, choose the
    canonical determinant by identifier-likeness (_id_rank); mark the mirror with
    reciprocal_of + suppressed=True. The kept direction gains bijection_note.
    Nothing is removed.
    """
    info = {c.name: c for c in router.columns()}
    by_pair: dict = {}
    for r in rules:
        if r.family in ("FD", "AFD") and len(r.lhs) == 1 and r.rhs:
            by_pair.setdefault(frozenset({r.lhs[0], r.rhs}), []).append(r)
    n_recip = 0
    for pair, group in by_pair.items():
        if len(pair) != 2:
            continue
        dirs = {(r.lhs[0], r.rhs): r for r in group}
        a, b = sorted(pair)
        fwd, rev = dirs.get((a, b)), dirs.get((b, a))
        if fwd is None or rev is None:
            continue
        det = min((a, b), key=lambda c: _id_rank(c, info))
        keep = fwd if fwd.lhs[0] == det else rev
        drop = rev if keep is fwd else fwd
        keep.bijection_note = f"`{a}` and `{b}` are 1:1 (bijective) in this snapshot"
        drop.reciprocal_of = repr(_fd_key(keep.lhs, keep.rhs))
        drop.suppressed = True
        n_recip += 1
    return rules, n_recip


# Filter 5b — minimal cover (no LHS supersets for same RHS)


def _filter_minimal_cover(rules: list[Level1Rule]) -> tuple[list[Level1Rule], int]:
    """Mark superset-LHS rules as subsumed when a proper-subset LHS exists for the same RHS.

    For each (rhs) group of FD/AFD/PFD rules, sort by ascending LHS arity then
    column names (deterministic), then walk the list: if any already-kept minimal
    LHS is a *proper subset* of the current rule's LHS, the current rule is
    dominated, so set subsumed_by to the minimal rule's canonical key and
    suppressed=True. A rule that already has subsumed_by set is never
    re-pointed; a rule suppressed by an earlier pass (e.g. constant-RHS) is
    marked subsumed like any other.

    Nothing is removed. Subsumed rules stay in the output so the SUPPRESSED lane
    can display them and the artifact retains full provenance.
    """
    by_rhs: dict = {}
    for r in rules:
        if r.family in ("FD", "AFD", "PFD") and r.rhs:
            by_rhs.setdefault(r.rhs, []).append(r)
    subsumed = 0
    for _rhs, group in by_rhs.items():
        group.sort(key=lambda r: (len(r.lhs), sorted(r.lhs)))
        kept_minimal: list[tuple] = []  # (frozenset_lhs, canonical_key)
        for r in group:
            lhs_set = frozenset(r.lhs)
            dom = next((m for m in kept_minimal if m[0] < lhs_set), None)
            if dom is not None and not r.subsumed_by:
                r.subsumed_by = dom[1]
                r.suppressed = True
                subsumed += 1
            else:
                kept_minimal.append((lhs_set, repr(_fd_key(r.lhs, r.rhs))))
    return rules, subsumed


def apply_filters(
    rules: list[Level1Rule],
    df: Any,
    router: ColumnTypeRouter,
    rule_catalog_l0: dict | None,
    config: Level1Config,
    *,
    structural: dict | None = None,
) -> tuple[list[Level1Rule], dict]:
    """Run the five filters in order and fill the dual representation on survivors.

    Returns:
        ``(surviving_rules, filter_stats)``.
    """
    input_count = len(rules)

    # Build column_distinct from the structural profiling pack, for the constant-RHS/LHS gate.
    # distinct_count excludes nulls, which is what that gate needs.
    column_distinct: dict[str, int] = {}
    if structural:
        for col_name, col_info in (structural.get("columns") or {}).items():
            if isinstance(col_info, dict):
                dc = col_info.get("distinct_count")
                if dc is not None:
                    column_distinct[col_name] = int(dc)

    l0_keys = _l0_fd_keys(rule_catalog_l0)
    candidate_keys = frozenset(frozenset([c.name]) for c in router.columns() if c.is_candidate_pk)
    fd_afd_keys = {_fd_key(r.lhs, r.rhs) for r in rules if r.family in ("FD", "AFD") and r.rhs}

    r1, d_sub = _filter_subsumption(rules, l0_keys)
    r2, d_triv = _filter_trivial(r1, candidate_keys, fd_afd_keys, column_distinct)
    r3, d_sup = _filter_support(r2, df, config)
    r4, d_int = _filter_interestingness(r3, router)
    r4, n_recip = _filter_reciprocal(r4, router)
    r4, n_subsumed = _filter_minimal_cover(r4)

    # Filter 5 — dual representation on every survivor (including subsumed).
    for r in r4:
        fill_dual_representation(r, router)

    # Deterministic order for byte-stable written arrays.
    r4.sort(
        key=lambda r: (
            r.family,
            len(r.lhs),
            list(r.lhs),
            r.rhs or "",
            tuple(r.predicates),
            r.predicate_repr,
        )
    )

    n_constant_rhs = sum(1 for r in r2 if r.trivial_reason == "constant_rhs")
    n_constant_lhs = sum(1 for r in r2 if r.trivial_reason == "constant_lhs")

    stats = {
        "input_count": input_count,
        "after_subsumption": len(r1),
        "after_trivial": len(r2),
        "after_support": len(r3),
        "after_interestingness": len(r4),
        "output_count": len(r4),
        "per_filter_dropped": {
            "subsumption": d_sub,
            "trivial": d_triv,
            "support": d_sup,
            "interestingness": d_int,
        },
        "constant_suppressed": {
            "constant_rhs": n_constant_rhs,
            "constant_lhs": n_constant_lhs,
        },
        "reciprocal_pairs": n_recip,
        "minimal_cover_subsumed": n_subsumed,
        "subsumption": ("skipped (no L0 catalog at this stage)" if not l0_keys else "applied"),
    }
    return r4, stats
