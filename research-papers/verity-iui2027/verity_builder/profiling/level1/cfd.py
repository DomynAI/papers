# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""CFD-style rules via conditional slicing on AFD output.

Derives conditional FD-style rules ``X → Y WHERE C = v`` by post-processing the
AFD set from ``afd.py``. It is a post-processing step, and no dedicated CFD discovery algorithm runs. Full CFD discovery
(CTANE / CFDMiner / FastCFD) enumerates column-pairs x value-patterns and is
intractable past ~15 columns / ~100K rows; slicing recovers the
*highest-value* CFDs — those where conditioning on one categorical value
collapses an otherwise-approximate FD to near-exactness — at
``O(|AFD|·|cat_cols|·max_cardinality)``. Semantically: "broken overall, but holds
perfectly for this slice" pins a DQ issue to an actionable category.

The violation rate used throughout is the row-based ``1 - support_rate`` from the
shared ``_support_stats`` helper (the same computation as ``_compute_fd``), computed
identically on the full frame and on each slice so the two are comparable. This
is intentionally distinct from Pyro's tuple-pair g1 threshold — AFD rules carry
either g1 (Pyro) or μ⁺ (TALE-Opt) in ``metric_value``, so a single uniform
recomputation is the only consistent basis for the band test.
"""

from __future__ import annotations

from typing import Any

from verity_builder.profiling.relationship import _MAX_PAIR_BUDGET

from .afd import _support_stats
from .router import ColumnTypeRouter
from .schemas import Level1Config, Level1Rule, RuleCondition, RuleProvenance

# A pure slice under 30 rows is likely coincidental, not a real conditional rule.
_MIN_SLICE_SIZE = 30
# Upper edge of the "meaningfully but not hopelessly violated" unconditional band.
_CFD_BAND_MAX = 0.08
# If one X→Y goes near-exact under many values of the same C, C is likely just
# correlated noise — keep only the purest few per (X→Y, C).
_TOP_N_PER_COND = 3
# Total CFDs kept per candidate AFD, to avoid explosion.
_MAX_CFD_PER_AFD = 10


def discover_cfds(
    df: Any,
    router: ColumnTypeRouter,
    afd_rules: list[Level1Rule],
    config: Level1Config,
    seed: int,
    version: str,
) -> tuple[list[Level1Rule], dict[str, Any]]:
    """Derive CFD-style rules from the AFD set; return ``(rules, stats)``.

    `stats`: ``{candidate_afds, slice_tests, emitted, slices_suppressed,
    truncated}`` — the reproducibility counts for the paper.
    """
    # Keep AFDs whose unconditional violation rate is in
    # [cfd_unconditional_min, _CFD_BAND_MAX]. Dedup by (lhs, rhs) so a rule found
    # by both Pyro and TALE-Opt is tested once; keep the AFD order for determinism.
    candidates: list[Level1Rule] = []
    seen: set = set()
    for rule in afd_rules:
        if rule.rhs is None:
            continue
        key = (tuple(rule.lhs), rule.rhs)
        if key in seen:
            continue
        u_support, _, _ = _support_stats(df, list(rule.lhs), rule.rhs)
        u_viol = 1.0 - u_support
        if config.cfd_unconditional_min <= u_viol <= _CFD_BAND_MAX:
            seen.add(key)
            candidates.append(rule)

    eligible_cond = sorted(
        (c.name for c in router.categorical() if c.distinct_count <= config.cfd_max_cardinality),
    )

    rules: list[Level1Rule] = []
    slice_tests = 0
    slices_suppressed = 0
    truncated = False

    for rule in candidates:
        lhs, rhs = list(rule.lhs), rule.rhs
        excluded = set(lhs) | {rhs}
        cond_cols = [c for c in eligible_cond if c not in excluded]

        per_afd: list[tuple] = []  # (e_slice, slice_size, C, v, n_groups, conflicting)
        for C in cond_cols:
            try:
                values = sorted(str(x) for x in df[C].dropna().unique())
            except Exception:
                continue
            per_cond: list[tuple] = []
            for v in values:
                if slice_tests >= _MAX_PAIR_BUDGET:
                    truncated = True
                    break
                slice_tests += 1
                r_slice = df[df[C].astype(str) == v]
                if len(r_slice) < _MIN_SLICE_SIZE:
                    continue
                s_support, n_groups, conflicting = _support_stats(r_slice, lhs, rhs)  # pyright: ignore[reportArgumentType]
                e_slice = 1.0 - s_support
                if e_slice <= config.cfd_slice_max:
                    per_cond.append((e_slice, len(r_slice), C, v, n_groups, conflicting))
            if truncated:
                break
            # Keep the top N per (X→Y, C); ties by (e_slice asc, -slice_size, value).
            per_cond.sort(key=lambda t: (t[0], -t[1], t[3]))
            per_afd.extend(per_cond[:_TOP_N_PER_COND])
            slices_suppressed += max(0, len(per_cond) - _TOP_N_PER_COND)

        per_afd.sort(key=lambda t: (t[0], -t[1], t[2], t[3]))
        kept = per_afd[:_MAX_CFD_PER_AFD]
        slices_suppressed += max(0, len(per_afd) - len(kept))

        for e_slice, slice_size, C, v, n_groups, conflicting in kept:
            rules.append(
                Level1Rule(
                    family="CFD",
                    algorithm="AFD-slice",
                    lhs=lhs,
                    rhs=rhs,
                    condition=RuleCondition(column=C, op="=", value=v),
                    metric="g1",
                    metric_value=round(e_slice, 6),
                    support_rate=round(1.0 - e_slice, 6),
                    n_groups=int(n_groups),
                    conflicting_groups=int(conflicting),
                    provenance=RuleProvenance(seed=int(seed), version=version),
                )
            )

    # Determinism: sort by (lhs, rhs, condition column, value, metric_value).
    rules.sort(
        key=lambda r: (
            r.lhs,
            r.rhs or "",
            r.condition.column if r.condition else "",
            r.condition.value if r.condition else "",
            r.metric_value,
        )
    )

    return rules, {
        "candidate_afds": len(candidates),
        "slice_tests": slice_tests,
        "emitted": len(rules),
        "slices_suppressed": slices_suppressed,
        "truncated": truncated,
    }
