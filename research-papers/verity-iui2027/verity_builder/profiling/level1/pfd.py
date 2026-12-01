# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Probabilistic functional dependency discovery (pFDTane, PerValue).

Discovers PFDs with Desbordante's **PFDTane** in **PerValue** mode, then keeps
only the **symmetric difference** against the AFD set from ``afd.py``: the dependencies
PFD finds that AFD did not. Those survivors go to the
``relationships.probabilistic_dependencies`` array (never merged into
``functional_dependencies``: PFDs are a distinct constraint class and the FD
table's deterministic/near/noisy tags do not apply).

Why **PerValue** and never **PerTuple**: PerTuple ≡ AFD's g3, so using it would
merely duplicate the AFD set and make the symmetric difference empty. PerValue
weights every distinct LHS *value* equally
(``P_PerValue(X→Y) = mean over LHS groups of (modal-RHS fraction in that group)``),
so it surfaces dependencies whose exceptions are spread *evenly across
categories* (a per-source / per-entity quirk) rather than concentrated in a few
frequent groups. **Do not "simplify" by switching to per_tuple**: it silently
destroys this family's only unique signal.

PFDTane's FD objects don't expose their score in this build, so each PFD's
PerValue is read back with Desbordante's own ``PFDVerifier``
(``pfd_verification``, ``get_error()`` with ``pfd_error_measure="per_value"``);
``P_PerValue = 1 - error``. Verified kwargs (desbordante==2.4.1):
``PFDTane().execute(error=<1-thr>, pfd_error_measure="per_value", max_lhs=<int>)``.
"""

from __future__ import annotations

from typing import Any

from .afd import _candidate_key_sets, _is_trivial, _support_stats
from .engine import DesbordanteSession
from .router import ColumnTypeRouter
from .schemas import Level1Config, Level1Rule, RuleProvenance


class _PerValueVerifier:
    """Reusable Desbordante PFDVerifier (PerValue) over the session string frame."""

    def __init__(self, session: DesbordanteSession) -> None:
        import desbordante

        self._col_index = {c: i for i, c in enumerate(session.column_names)}
        self._algo = desbordante.pfd_verification.algorithms.Default()
        self._algo.load_data(table=session.string_frame)
        self._cache: dict[tuple, float] = {}

    def per_value(self, lhs: list[str], rhs: str) -> float:
        """P_PerValue(lhs → rhs) = 1 - Desbordante's per_value error."""
        key = (tuple(sorted(lhs)), rhs)
        if key in self._cache:
            return self._cache[key]
        self._algo.execute(
            lhs_indices=[self._col_index[c] for c in lhs],
            rhs_indices=[self._col_index[rhs]],
            pfd_error_measure="per_value",
        )
        score = 1.0 - float(self._algo.get_error())
        self._cache[key] = score
        return score


def discover_pfds(
    session: DesbordanteSession,
    router: ColumnTypeRouter,
    structural: dict[str, Any],
    afd_rules: list[Level1Rule],
    config: Level1Config,
    seed: int,
    version: str,
    *,
    pfd_available: bool = True,
) -> tuple[list[Level1Rule], dict[str, Any]]:
    """Discover PerValue PFDs minus the AFD set; return ``(rules, stats)``.

    `stats`: ``{pfd_raw, pfd_inter_afd, pfd_minus_afd, skipped, note}`` — the
    symmetric-difference count is the headline "unique PFD contribution" number.
    """
    if not pfd_available:
        return [], {
            "pfd_raw": 0,
            "pfd_inter_afd": 0,
            "pfd_minus_afd": 0,
            "skipped": True,
            "note": "PFDTane unavailable in build; PFD skipped.",
        }

    import desbordante

    algo = desbordante.pfd.algorithms.PFDTane()
    session.run(
        algo,
        error=float(1.0 - config.pfd_per_value_min),
        pfd_error_measure="per_value",
        max_lhs=int(config.max_lhs_arity),
    )

    col_names = session.column_names
    raw_df = session.raw_frame
    n_rows = len(raw_df)
    verifier = _PerValueVerifier(session)

    key_sets = _candidate_key_sets(structural)
    lhs_excluded = {c.name for c in router.categorical() if c.cardinality_class == "high"}
    afd_keys = {(tuple(sorted(r.lhs)), r.rhs) for r in afd_rules}

    pfd_raw = 0
    inter = 0
    rules: list[Level1Rule] = []

    for fd in algo.get_fds():
        lhs = sorted(col_names[i] for i in fd.lhs_indices)
        rhs = col_names[fd.rhs_index]
        if not lhs or len(lhs) > config.max_lhs_arity:
            continue
        if _is_trivial(lhs, rhs, key_sets, lhs_excluded):
            continue

        score = verifier.per_value(lhs, rhs)
        if score < config.pfd_per_value_min:
            continue
        pfd_raw += 1

        # Symmetric difference: drop anything AFD already found.
        if (tuple(lhs), rhs) in afd_keys:
            inter += 1
            continue

        support, n_groups, conflicting = _support_stats(raw_df, lhs, rhs)
        # Per-value averaging over near-singleton groups is meaningless.
        if n_groups > 0.5 * n_rows:
            continue

        rules.append(
            Level1Rule(
                family="PFD",
                algorithm="PFDTane",
                lhs=lhs,
                rhs=rhs,
                metric="per_value",
                metric_value=round(score, 6),
                support_rate=round(support, 6),
                n_groups=n_groups,
                conflicting_groups=conflicting,
                provenance=RuleProvenance(seed=int(seed), version=version),
            )
        )

    rules.sort(key=lambda r: (-r.metric_value, len(r.lhs), r.lhs, r.rhs or ""))

    return rules, {
        "pfd_raw": pfd_raw,
        "pfd_inter_afd": inter,
        "pfd_minus_afd": len(rules),
        "skipped": False,
        "note": None,
    }
