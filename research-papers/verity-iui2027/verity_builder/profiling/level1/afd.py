# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Approximate functional dependency discovery (Pyro g1 and TALE-Opt).

Two complementary strategies, unioned and merged into ``functional_dependencies``:

* **Pyro** (Desbordante) with the **g1** error metric at ``ε = afd_epsilon`` —
  *coverage*: every AFD whose violation rate is below the threshold. Pyro's FD
  objects don't expose their error in this build, so each returned AFD's g1 is
  read back with Desbordante's own ``FDVerifier`` (``afd_verification``) — the
  same metric and null handling Pyro used, not a re-implementation.
* **TALE-Opt** (top-k by μ⁺) — *ranking*, threshold-free. Native TALE-Opt is not
  shipped by Desbordante, so a deterministic μ⁺-style ranker stands in
  (``algorithm="TALE-Opt(approx)"``, recorded as ``tale_mode="approx"``). It
  scores every candidate by ``(1 - g1) · log2(n_groups)`` and keeps the top-k —
  rewarding low violation *and* high LHS-partition resolution.

g1 = violating ordered tuple-pairs / (|r|²-|r|): cross-attribute comparable and
well calibrated at low ε. Support / group stats are recomputed so the merged
record stays comparable to the exact FDs from ``fd.py``; the g1 (or
μ⁺) value is preserved in ``metric_value`` for the per-rule confidence histograms.
"""

from __future__ import annotations

import concurrent.futures
import math
import time
from itertools import combinations
from typing import Any

from verity_builder.profiling.relationship import _MAX_PAIR_BUDGET

from .engine import DesbordanteSession
from .router import ColumnTypeRouter
from .schemas import Level1Config, Level1Rule, RuleProvenance

# g1's |r|²-|r| denominator is small and noisy below ~50 rows; skip AFD there.
_MIN_ROWS = 50
# Treat a g1 below this as "exact": HyFD in fd.py already reports it.
_EXACT_EPS = 1e-9


class _G1Verifier:
    """Reusable Desbordante FDVerifier over the session's string frame."""

    def __init__(self, session: DesbordanteSession) -> None:
        import desbordante

        self._col_index = {c: i for i, c in enumerate(session.column_names)}
        self._algo = desbordante.afd_verification.algorithms.Default()
        self._algo.load_data(table=session.string_frame)
        self._cache: dict[tuple, float] = {}

    def g1(self, lhs: list[str], rhs: str) -> float:
        key = (tuple(sorted(lhs)), rhs)
        if key in self._cache:
            return self._cache[key]
        lhs_idx = [self._col_index[c] for c in lhs]
        rhs_idx = [self._col_index[rhs]]
        self._algo.execute(lhs_indices=lhs_idx, rhs_indices=rhs_idx)
        err = float(self._algo.get_error())
        self._cache[key] = err
        return err


def _support_stats(raw_df: Any, lhs: list[str], rhs: str) -> tuple[float, int, int]:
    """(support_rate, n_groups, conflicting_groups) on the raw frame.

    Mirrors relationship._compute_fd's math but is **ungated**: that helper
    returns None below 0.95 support, which would discard the dirtier AFDs
    TALE-Opt is meant to surface. Nulls are dropped (raw-frame semantics).
    """
    all_cols = list(lhs) + [rhs]
    mask = raw_df[all_cols].notna().all(axis=1)
    sub = raw_df.loc[mask, all_cols]
    n_valid = len(sub)
    if n_valid == 0:
        return 0.0, 0, 0
    grp_nu = sub.groupby(lhs, sort=True)[rhs].nunique()
    n_groups = len(grp_nu)
    conflicting = int((grp_nu > 1).sum())
    grp_reset = grp_nu.rename("_nu").reset_index()
    merged = sub.merge(grp_reset, on=lhs, how="left")
    n_det = int((merged["_nu"] == 1).sum())
    return n_det / n_valid, n_groups, conflicting


def _eligible_columns(router: ColumnTypeRouter) -> tuple[list[str], list[str]]:
    """(all_eligible, lhs_pool). LHS pool drops high-cardinality free-text cols."""
    all_cols = sorted(c.name for c in (router.categorical() + router.numeric() + router.datetime()))
    excluded = {c.name for c in router.categorical() if c.cardinality_class == "high"}
    lhs_pool = [c for c in all_cols if c not in excluded]
    return all_cols, lhs_pool


def _candidate_key_sets(structural: dict[str, Any]) -> list[frozenset[str]]:
    cols = structural.get("columns", {})
    singles = [frozenset([c]) for c, d in cols.items() if d.get("is_candidate_pk", False)]
    composites = [frozenset(pair) for pair in structural.get("candidate_keys", {}).get("composite_pairs", [])]
    return singles + composites


def _is_trivial(lhs: list[str], rhs: str, key_sets: list[frozenset[str]], lhs_excluded: set[str]) -> bool:
    lhs_set = frozenset(lhs)
    if rhs in lhs_set:
        return True
    if any(key <= lhs_set for key in key_sets):
        return True
    if lhs_set & lhs_excluded:
        return True
    return False


def _run_pyro(
    session: DesbordanteSession,
    router: ColumnTypeRouter,
    structural: dict[str, Any],
    config: Level1Config,
    seed: int,
    version: str,
    verifier: _G1Verifier,
    key_sets: list[frozenset[str]],
    lhs_excluded: set[str],
    *,
    time_limit_s: int | None = None,
) -> list[Level1Rule]:
    import desbordante

    algo = desbordante.afd.algorithms.Pyro()

    run_kwargs: dict[str, Any] = dict(
        error=float(config.afd_epsilon),
        max_lhs=int(config.max_lhs_arity),
        seed=int(seed),
    )
    # Pass time_limit natively if Pyro exposes the option (units: seconds).
    if time_limit_s is not None:
        try:
            if "time_limit" in set(algo.get_possible_options()):
                run_kwargs["time_limit"] = int(time_limit_s)
        except Exception:
            pass

    # Also bound Pyro with a thread timeout, so Python can abandon the blocking
    # C++ call once it exceeds the budget. The thread may run to completion, but
    # TALE-Opt runs without waiting for it. Do not use ThreadPoolExecutor as a
    # context manager: its __exit__ calls shutdown(wait=True), which blocks on
    # timeout.
    if time_limit_s is not None and time_limit_s > 0:
        _pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        _fut = _pool.submit(session.run, algo, **run_kwargs)
        try:
            _fut.result(timeout=float(time_limit_s))
        except concurrent.futures.TimeoutError:
            _pool.shutdown(wait=False)
            return []
        _pool.shutdown(wait=False)
    else:
        session.run(algo, **run_kwargs)
    col_names = session.column_names
    raw_df = session.raw_frame

    rules: list[Level1Rule] = []
    for fd in algo.get_fds():
        lhs = sorted(col_names[i] for i in fd.lhs_indices)
        rhs = col_names[fd.rhs_index]
        if not lhs or len(lhs) > config.max_lhs_arity:
            continue
        if _is_trivial(lhs, rhs, key_sets, lhs_excluded):
            continue
        g1 = verifier.g1(lhs, rhs)
        # Drop exact FDs (HyFD owns them); keep 0 < g1 ≤ ε.
        if g1 <= _EXACT_EPS or g1 > config.afd_epsilon:
            continue
        support, n_groups, conflicting = _support_stats(raw_df, lhs, rhs)
        rules.append(
            Level1Rule(
                family="AFD",
                algorithm="Pyro",
                lhs=lhs,
                rhs=rhs,
                metric="g1",
                metric_value=round(g1, 6),
                support_rate=round(support, 6),
                n_groups=n_groups,
                conflicting_groups=conflicting,
                provenance=RuleProvenance(seed=int(seed), version=version),
            )
        )
    return rules


def _run_tale_opt(
    session: DesbordanteSession,
    router: ColumnTypeRouter,
    structural: dict[str, Any],
    config: Level1Config,
    seed: int,
    version: str,
    verifier: _G1Verifier,
    key_sets: list[frozenset[str]],
    lhs_excluded: set[str],
    *,
    time_limit_s: int | None = None,
) -> list[Level1Rule]:
    all_cols, lhs_pool = _eligible_columns(router)
    raw_df = session.raw_frame

    scored: list[tuple] = []  # (mu_plus, g1, lhs_tuple, rhs, support, n_groups, conflicting)
    budget = _MAX_PAIR_BUDGET
    pair_count = 0
    t0 = time.perf_counter()

    for arity in range(1, int(config.max_lhs_arity) + 1):
        if pair_count >= budget:
            break
        if time_limit_s is not None and (time.perf_counter() - t0) > time_limit_s:
            break
        for lhs_combo in combinations(lhs_pool, arity):
            if pair_count >= budget:
                break
            if time_limit_s is not None and (time.perf_counter() - t0) > time_limit_s:
                break
            lhs = list(lhs_combo)
            for rhs in all_cols:
                if pair_count >= budget:
                    break
                if _is_trivial(lhs, rhs, key_sets, lhs_excluded):
                    continue
                pair_count += 1
                support, n_groups, conflicting = _support_stats(raw_df, lhs, rhs)
                if n_groups < 2:
                    continue  # no resolution → μ⁺ degenerate
                g1 = verifier.g1(lhs, rhs)
                mu_plus = (1.0 - g1) * math.log2(n_groups)
                scored.append((mu_plus, g1, tuple(sorted(lhs)), rhs, support, n_groups, conflicting))

    # Rank by μ⁺ desc; ties broken by (g1 asc, sorted(lhs), rhs).
    scored.sort(key=lambda t: (-t[0], t[1], t[2], t[3]))
    top = scored[: int(config.tale_top_k)]

    rules: list[Level1Rule] = []
    for mu_plus, g1, lhs_t, rhs, support, n_groups, conflicting in top:
        rules.append(
            Level1Rule(
                family="AFD",
                algorithm="TALE-Opt(approx)",
                lhs=list(lhs_t),
                rhs=rhs,
                metric="mu_plus",
                metric_value=round(mu_plus, 6),
                support_rate=round(support, 6),
                n_groups=n_groups,
                conflicting_groups=conflicting,
                provenance=RuleProvenance(seed=int(seed), version=version),
            )
        )
    return rules


def discover_afds(
    session: DesbordanteSession,
    router: ColumnTypeRouter,
    structural: dict[str, Any],
    config: Level1Config,
    seed: int,
    version: str,
    *,
    pyro_available: bool = True,
    time_limit_s: int | None = None,
) -> tuple[list[Level1Rule], dict[str, Any]]:
    """Discover AFDs (Pyro and TALE-Opt) and return ``(rules, stats)``.

    `stats` records the reproducibility counts the paper needs:
    ``{n_pyro, n_tale, n_union, n_overlap, tale_mode, skipped, note}``.
    """
    n_rows = len(session.raw_frame)
    if n_rows < _MIN_ROWS:
        return [], {
            "n_pyro": 0,
            "n_tale": 0,
            "n_union": 0,
            "n_overlap": 0,
            "tale_mode": "approx",
            "skipped": True,
            "note": f"AFD skipped: {n_rows} rows < {_MIN_ROWS} (g1 too noisy).",
        }

    verifier = _G1Verifier(session)
    key_sets = _candidate_key_sets(structural)
    lhs_excluded = {c.name for c in router.categorical() if c.cardinality_class == "high"}

    # Column count guard: Pyro's lattice search is O(2^cols); skip it on wide
    # tables and fall through to TALE-Opt which is bounded by _MAX_PAIR_BUDGET.
    all_cols, _ = _eligible_columns(router)
    pyro_col_skip = pyro_available and len(all_cols) > config.afd_max_cols

    # Effective per-run limit: caller may pass remaining budget; config caps it.
    effective_limit: int | None = None
    if pyro_available and not pyro_col_skip:
        cfg_limit = int(config.afd_time_limit_s) if config.afd_time_limit_s > 0 else None
        if cfg_limit is not None and time_limit_s is not None:
            effective_limit = min(cfg_limit, time_limit_s)
        else:
            effective_limit = cfg_limit if cfg_limit is not None else time_limit_s

    note: str | None = None
    pyro_rules: list[Level1Rule] = []
    t_pyro_start = time.perf_counter()
    if pyro_col_skip:
        note = (
            f"Pyro skipped: {len(all_cols)} eligible columns > afd_max_cols={config.afd_max_cols}; "
            "ran TALE-Opt(approx) only."
        )
    elif pyro_available:
        pyro_rules = _run_pyro(
            session,
            router,
            structural,
            config,
            seed,
            version,
            verifier,
            key_sets,
            lhs_excluded,
            time_limit_s=effective_limit,
        )
        if not pyro_rules and effective_limit is not None:
            # Empty result after a timed run — could be timeout or genuinely no AFDs.
            note = f"Pyro returned 0 rules (time_limit={effective_limit}s; may have timed out)."
    else:
        note = "Pyro unavailable in build; ran TALE-Opt(approx) ranker only."

    # Budget remaining for TALE-Opt: subtract what Pyro already consumed.
    tale_limit: int | None = None
    if time_limit_s is not None:
        pyro_elapsed = time.perf_counter() - t_pyro_start
        tale_limit = max(1, time_limit_s - int(pyro_elapsed))

    tale_rules = _run_tale_opt(
        session,
        router,
        structural,
        config,
        seed,
        version,
        verifier,
        key_sets,
        lhs_excluded,
        time_limit_s=tale_limit,
    )

    pyro_keys = {(tuple(r.lhs), r.rhs) for r in pyro_rules}
    tale_keys = {(tuple(r.lhs), r.rhs) for r in tale_rules}
    union = pyro_rules + tale_rules

    # Deterministic ordering that respects each method's natural rank: Pyro by
    # g1 ascending (lower violation first), TALE-Opt by μ⁺ descending (strongest
    # first). A single metric_value-ascending sort would scramble the TALE-Opt
    # ranking, so the primary key is metric-aware.
    def _order_key(r: Level1Rule) -> tuple[str, float, int, list[str], str]:
        primary = -r.metric_value if r.metric == "mu_plus" else r.metric_value
        return (r.algorithm, primary, len(r.lhs), r.lhs, r.rhs or "")

    union.sort(key=_order_key)

    stats = {
        "n_pyro": len(pyro_rules),
        "n_tale": len(tale_rules),
        "n_union": len(pyro_keys | tale_keys),
        "n_overlap": len(pyro_keys & tale_keys),
        "tale_mode": "approx",
        "skipped": False,
        "note": note,
    }
    return union, stats
