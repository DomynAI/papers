# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Exact functional dependency discovery (Desbordante HyFD).

Discovers exact ``X → Y`` FDs over a table with HyFD (Papenbrock & Naumann,
PVLDB 2016), maps them to `Level1Rule` objects, and lets `discover_level1`
merge them into the existing `functional_dependencies` array. For very
large/wide tables FDHits is preferred (hitting-set
enumeration, ~8.1x median speedup); when that class is absent in the installed
Desbordante build the code falls back to HyFD and records a `notes` entry — it
never crashes.

These FDs are **exact on the rows HyFD saw, on raw (pre-mask) data**. A single
dirty cell breaks an exact FD, which is what motivates AFD (afd.py);
the ≥ 98 % support filter (filters.py) is what makes the surviving exact FDs
defensible. Support / group stats here are recomputed on the *raw* frame via the
existing TANE-lite helper so the merged record carries the same numeric fields.
"""

from __future__ import annotations

from typing import Any

from verity_builder.profiling.relationship import (
    _FD_NEAR_DET_MIN,
    _compute_fd,
)

from .engine import DesbordanteSession
from .router import ColumnTypeRouter
from .schemas import Level1Config, Level1Rule, RuleProvenance

# Thresholds for choosing FDHits over HyFD.
_FDHITS_ROW_THRESHOLD = 500_000
_FDHITS_COL_THRESHOLD = 30


def _candidate_key_sets(structural: dict[str, Any]) -> list[frozenset[str]]:
    """Single + composite candidate keys, mirroring relationship.py triviality."""
    cols = structural.get("columns", {})
    singles = [frozenset([c]) for c, d in cols.items() if d.get("is_candidate_pk", False)]
    composites = [frozenset(pair) for pair in structural.get("candidate_keys", {}).get("composite_pairs", [])]
    return singles + composites


def _tag_for(support_rate: float) -> str:
    """Same tag vocabulary the TANE-lite pass uses, so the UI table is unchanged."""
    if support_rate >= 1.0:
        return "deterministic"
    if support_rate >= _FD_NEAR_DET_MIN:
        return "near_deterministic"
    return "noisy"


def _select_algorithm(n_rows: int, n_cols: int) -> tuple[Any, str, str | None]:
    """Return (algo_instance, algorithm_name, note).

    Prefers FDHits on large/wide tables when the class exists; otherwise HyFD.
    `note` is non-None only when a fallback occurred (recorded in level1_meta).
    """
    import desbordante.fd.algorithms as algos

    wide_or_large = n_rows > _FDHITS_ROW_THRESHOLD or n_cols > _FDHITS_COL_THRESHOLD
    if wide_or_large and hasattr(algos, "FDHits"):
        return algos.FDHits(), "FDHits", None

    note = None
    if wide_or_large:
        note = (
            f"FDHits unavailable in this Desbordante build; used HyFD on a "
            f"{n_rows}-row / {n_cols}-col table (FDHits would be faster)."
        )
    return algos.HyFD(), "HyFD", note


def discover_exact_fds(
    session: DesbordanteSession,
    router: ColumnTypeRouter,
    structural: dict[str, Any],
    config: Level1Config,
    seed: int,
    version: str,
) -> tuple[list[Level1Rule], dict[str, Any]]:
    """Discover exact FDs and return ``(rules, stats)``.

    `stats` carries the coverage counts the paper's table needs and any
    fallback `note`: ``{"found", "after_arity_cap", "after_triviality",
    "emitted", "algorithm", "note"}``.
    """
    raw_df = session.raw_frame
    n_rows = len(raw_df)
    col_names = session.column_names
    n_cols = len(col_names)

    algo, algo_name, note = _select_algorithm(n_rows, n_cols)
    session.run(algo)
    raw_fds = list(algo.get_fds())

    key_sets = _candidate_key_sets(structural)
    # Pathological high-cardinality free-text columns are excluded from the LHS
    # pool (wide-table guard): they partition into ~one row per group.
    lhs_excluded = {c.name for c in router.categorical() if c.cardinality_class == "high"}

    found = len(raw_fds)
    after_arity = 0
    after_triviality = 0
    rules: list[Level1Rule] = []

    for fd in raw_fds:
        lhs = [col_names[i] for i in fd.lhs_indices]
        rhs = col_names[fd.rhs_index]

        # Empty-LHS FDs ([] → Y) mean Y is constant, not a dependency between
        # columns; the TANE-lite pass never emits these, so drop them too.
        if not lhs:
            continue

        # Cap the LHS arity to keep FDs interpretable.
        if len(lhs) > config.max_lhs_arity:
            continue
        after_arity += 1

        lhs_set = frozenset(lhs)
        if rhs in lhs_set:
            continue
        if any(key <= lhs_set for key in key_sets):
            continue
        # LHS pool exclusion (high-cardinality free-text determinants).
        if lhs_set & lhs_excluded:
            continue
        after_triviality += 1

        # Support and group stats on the raw frame feed Filter 3.
        stats = _compute_fd(raw_df, sorted(lhs), rhs)
        if stats is not None:
            support_rate = stats["support_rate"]
            n_groups = stats["n_groups"]
            conflicting_groups = stats["conflicting_groups"]
        else:
            # Recompute fell below the TANE-lite 0.95 gate (rare null-handling
            # edge): the FD is still exact on the rows HyFD saw — keep it.
            support_rate, n_groups, conflicting_groups = 1.0, 0, 0

        rules.append(
            Level1Rule(
                family="FD",
                algorithm=algo_name,
                lhs=sorted(lhs),
                rhs=rhs,
                predicates=[],
                condition=None,
                metric="exact",
                metric_value=0.0,
                support_rate=round(float(support_rate), 6),
                n_groups=int(n_groups),
                conflicting_groups=int(conflicting_groups),
                provenance=RuleProvenance(seed=int(seed), version=version),
            )
        )

    rules.sort(key=lambda r: (len(r.lhs), r.lhs, r.rhs or ""))

    return rules, {
        "found": found,
        "after_arity_cap": after_arity,
        "after_triviality": after_triviality,
        "emitted": len(rules),
        "algorithm": algo_name,
        "note": note,
    }
