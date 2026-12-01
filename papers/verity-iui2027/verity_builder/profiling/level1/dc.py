# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Approximate denial-constraint discovery (Desbordante FastADC).

A denial constraint is ``∀ t,t' ¬(p₁ ∧ … ∧ pₘ)`` with each ``pᵢ`` a comparison
``t.A θ t'.B``, ``θ ∈ {=,≠,<,≤,>,≥}``. DCs are the most expressive family — they
add cross-row ordering and sign constraints (e.g. "no settlement precedes its
trade") that FD-style discovery cannot represent. We discover **approximate**
DCs only (``g1 ≤ dc_g1_max``): exact DCs on raw, pre-mask data memorise residual
dirt, so the ceiling is what keeps them robust.

Build-specific facts (desbordante==2.4.1, confirmed by probe):

* ``FastADC().execute(evidence_threshold=<g1_max>, allow_cross_columns=True,
  shard_length=<=n_rows>)``. ``evidence_threshold`` is the approximate ceiling
  (max fraction of evidence violations); there is no ``seed`` (deterministic
  given fixed column order) and no per-attribute predicate switch — so the
  predicate-space restriction is enforced as a **post-filter** on the parsed DC
  string.
* This build emits **cross-tuple** predicates only (``t.A θ s.B``); it does not
  produce same-tuple atoms (``t.A θ t.B``), so a same-tuple constraint
  surfaces here in its equivalent cross-tuple form. FastADC's ``s`` is written ``t'`` here.
* DC objects expose no accessors — only ``str(dc)`` (e.g.
  ``"¬{ t.a < s.a ∧ t.b >= s.b }"``) — so predicates are parsed from that string.
* Per-DC g1 is read with ``DCVerification`` (``get_violations()`` count /
  ordered-pair count). FastADC returns no per-DC value, and we never re-enumerate
  pairs in Python; verification is C++-side and guarded by a row ceiling.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .engine import DesbordanteSession, coerce_to_string_frame
from .router import ColumnTypeRouter
from .schemas import Level1Config, Level1Rule, RuleProvenance

if TYPE_CHECKING:
    import pandas as pd

# FastADC's PLI shard size must not exceed the row count.
_DEFAULT_SHARD = 350
# Cap rows: FastADC is O(n²) in rows, as (n/shard_length)² shard-pair
# comparisons, so 1k rows give about 9 pairs.
_DC_MAX_ROWS = 1_000
# Above this row count, skip per-DC g1 verification (quadratic pair materialisation).
_DC_VERIFY_MAX_ROWS = 1_000
# Column cap *per semantic group*: 6 cols → ~216 predicates with 1k rows is
# tractable (dense evidence prunes the lattice aggressively).  Groups wider
# than this keep the top-priority ordering-capable columns.
_DC_MAX_COLUMNS_PER_GROUP = 6

_PRED_RE = re.compile(r"\s*([ts])\.(.+?)\s*(>=|<=|!=|==|<|>|=)\s*([ts])\.(.+?)\s*$")

# Normalised operator → the relation set it permits (L<, E=, G>). Two predicates
# on the same operand pair are contradictory iff their sets are disjoint.
_REL_SET = {
    "<": {"L"},
    "<=": {"L", "E"},
    ">": {"G"},
    ">=": {"G", "E"},
    "=": {"E"},
    "!=": {"L", "G"},
}
_ORDERING_OPS = {"<", "<=", ">", ">="}


class _Predicate:
    """One parsed DC atom: ``<lt>.<lcol> <op> <rt>.<rcol>`` (lt/rt ∈ {t, t'})."""

    __slots__ = ("lcol", "lt", "op", "rcol", "rt")

    def __init__(self, lt: str, lcol: str, op: str, rt: str, rcol: str) -> None:
        self.lt, self.lcol, self.op, self.rt, self.rcol = lt, lcol, op, rt, rcol

    @property
    def operand_pair(self) -> tuple:
        return (self.lt, self.lcol, self.rt, self.rcol)

    def canonical(self) -> str:
        return f"{self.lt}.{self.lcol} {self.op} {self.rt}.{self.rcol}"

    def sort_key(self) -> tuple:
        return (self.lcol, self.op, self.rcol, self.lt, self.rt)


def _parse_dc(dc_str: str) -> list[_Predicate] | None:
    """Parse ``¬{ p₁ ∧ p₂ … }`` into normalised predicates; None if malformed."""
    s = dc_str.strip()
    try:
        body = s[s.index("{") + 1 : s.rindex("}")].strip()
    except ValueError:
        return None
    preds: list[_Predicate] = []
    for atom in body.split("∧"):
        m = _PRED_RE.match(atom)
        if not m:
            return None
        lt, lcol, op, rt, rcol = m.groups()
        op = "=" if op == "==" else op
        # Write FastADC's second tuple 's' as t'.
        lt = "t" if lt == "t" else "t'"
        rt = "t" if rt == "t" else "t'"
        preds.append(_Predicate(lt, lcol.strip(), op, rt, rcol.strip()))
    return preds


def _is_tautology(preds: list[_Predicate]) -> bool:
    """True if the conjunction can never hold (so ¬(…) is always true)."""
    by_pair: dict[tuple, set] = {}
    for p in preds:
        rel = _REL_SET.get(p.op)
        if rel is None:
            continue
        prev = by_pair.get(p.operand_pair)
        if prev is None:
            by_pair[p.operand_pair] = set(rel)
        else:
            prev &= rel
            if not prev:  # disjoint → contradictory → tautological DC
                return True
    return False


def _violates_restriction(preds: list[_Predicate], col_type: dict, group_of: dict) -> bool:
    """True if any predicate breaks the type/semantic-group restriction."""
    for p in preds:
        lt_type = col_type.get(p.lcol)
        rt_type = col_type.get(p.rcol)
        if lt_type is None or rt_type is None:
            return True  # references a column outside the router buckets
        # Categorical columns admit only = / ≠.
        if p.op in _ORDERING_OPS and (lt_type == "categorical" or rt_type == "categorical"):
            return True
        # Cross-column predicates only within the same semantic group.
        if p.lcol != p.rcol and group_of.get(p.lcol) != group_of.get(p.rcol):
            return True
    return False


def _fd_equivalent_key(preds: list[_Predicate]) -> tuple | None:
    """If the DC is ``¬(t.X = t'.X ∧ t.Y ≠ t'.Y)`` return the FD key ((X,), Y)."""
    if len(preds) != 2:
        return None
    eq = [p for p in preds if p.op == "="]
    ne = [p for p in preds if p.op == "!="]
    if len(eq) != 1 or len(ne) != 1:
        return None
    x, y = eq[0], ne[0]
    # Both must compare a column to itself across the two tuples.
    if x.lcol != x.rcol or y.lcol != y.rcol:
        return None
    return ((x.lcol,), y.lcol)


def _select_dc_groups(router: ColumnTypeRouter) -> tuple[list[list[str]], int]:
    """Column groups for per-group FastADC runs.  Returns (groups, n_dropped).

    Splits eligible columns by semantic group, caps each group at
    _DC_MAX_COLUMNS_PER_GROUP with ordering-capable columns prioritised.
    Groups with < 2 eligible columns are excluded.  Columns excluded:
    candidate PKs, all-null (handled upstream), high-cardinality free-text.
    """
    ordering_names = {c.name for c in router.numeric() + router.datetime() if not c.is_candidate_pk}
    categorical_names = {
        c.name for c in router.categorical() if c.cardinality_class != "high" and not c.is_candidate_pk
    }

    groups: list[list[str]] = []
    n_dropped = 0
    for group in router.same_semantic_groups():
        ordering = sorted(c for c in group if c in ordering_names)
        categorical = sorted(c for c in group if c in categorical_names)
        ranked = ordering + categorical
        if len(ranked) < 2:
            continue
        selected = ranked[:_DC_MAX_COLUMNS_PER_GROUP]
        n_dropped += max(0, len(ranked) - len(selected))
        groups.append(selected)
    return groups, n_dropped


def _build_group_frame(raw_df: pd.DataFrame, cols: list[str], numeric_names: set) -> pd.DataFrame:
    """FastADC-ready frame for one semantic group's columns.

    Numeric columns kept numeric (ordering semantics); others string-coerced
    (datetimes → ISO-8601, lexically = chronologically ordered).  Rows with
    any null/empty value are dropped — FastADC chokes on empty coordinates.
    """
    import numpy as np
    import pandas as pd

    keep = [c for c in cols if c in raw_df.columns]
    out = {}
    for col in keep:
        if col in numeric_names:
            out[col] = pd.to_numeric(raw_df[col], errors="coerce")
        else:
            s = coerce_to_string_frame(raw_df[[col]])[col]
            out[col] = s.replace("", np.nan)
    return pd.DataFrame(out).dropna(axis=0, how="any").reset_index(drop=True)


class _DCVerifier:
    """Reusable DCVerification; returns exact g1 for a FastADC DC string.

    DCVerification does not parse FastADC's ``¬{ p₁ ∧ p₂ }`` form — it silently
    returns zero violations. Its grammar is ``!( p₁ and p₂ … )`` with ``==`` /
    ``s.`` retained, so the FastADC string is converted before verifying.
    """

    def __init__(self, dc_df: pd.DataFrame, n_rows: int) -> None:
        import desbordante

        self._algo = desbordante.dc_verification.algorithms.Default()
        self._algo.load_data(table=dc_df)
        self._pairs = max(1, n_rows * (n_rows - 1))

    @staticmethod
    def _to_verifier_syntax(dc_str: str) -> str:
        body = dc_str[dc_str.index("{") + 1 : dc_str.rindex("}")].strip()
        return "!( " + body.replace(" ∧ ", " and ") + " )"

    def g1(self, dc_str: str) -> float:
        self._algo.execute(
            denial_constraint=self._to_verifier_syntax(dc_str),
            do_collect_violations=True,
        )
        return len(self._algo.get_violations()) / self._pairs


def discover_dcs(
    session: DesbordanteSession,
    router: ColumnTypeRouter,
    structural: dict[str, Any],
    config: Level1Config,
    seed: int,
    version: str,
    *,
    fd_keys: set | None = None,
    dc_available: bool = True,
) -> tuple[list[Level1Rule], dict[str, Any]]:
    """Discover approximate DCs and return ``(rules, stats)``.

    Run FastADC once per semantic group, not once over all columns, so each
    call's predicate space stays bounded (≤ _DC_MAX_COLUMNS_PER_GROUP columns)
    instead of growing exponentially with table width. This is equivalent to
    one global run because _violates_restriction drops every cross-group
    predicate.

    `stats`: ``{dc_raw, dc_post_filter, verified, n_groups, columns_dropped, skipped, note}``.
    """
    if not dc_available:
        return [], {
            "dc_raw": 0,
            "dc_post_filter": 0,
            "verified": False,
            "n_groups": 0,
            "skipped": True,
            "note": "FastADC unavailable in build; DC skipped.",
        }

    import desbordante
    import numpy as np

    fd_keys = fd_keys or set()
    numeric_names = {c.name for c in router.numeric()}

    groups, n_cols_dropped = _select_dc_groups(router)
    if not groups:
        return [], {
            "dc_raw": 0,
            "dc_post_filter": 0,
            "verified": False,
            "n_groups": 0,
            "columns_dropped": n_cols_dropped,
            "skipped": False,
            "note": "No semantic group has ≥2 eligible columns for DC discovery.",
        }

    # Downsample raw frame once (deterministic; shared across all groups)
    raw = session.raw_frame
    n_rows_original = len(raw)
    n_rows_sampled: int | None = None
    if n_rows_original > _DC_MAX_ROWS:
        rng = np.random.default_rng(int(seed) % (2**31))
        raw = raw.sample(
            n=_DC_MAX_ROWS,
            random_state=int(rng.integers(0, 2**31)),
        ).reset_index(drop=True)
        n_rows_sampled = n_rows_original

    # Column-type and semantic-group maps for the post-filter
    col_type = {c.name: c.type_class for c in router.categorical() + router.numeric() + router.datetime()}
    group_of: dict[str, int] = {}
    for gi, grp in enumerate(router.same_semantic_groups()):
        for name in grp:
            group_of[name] = gi

    GroupEntry = tuple  # (raw_dcs: list[str], verifier: _DCVerifier | None)
    group_entries: list[GroupEntry] = []  # pyright: ignore[reportInvalidTypeForm]
    all_raw_count = 0

    for group_cols in groups:
        gf = _build_group_frame(raw, group_cols, numeric_names)
        n_grows = len(gf)
        if gf.shape[1] < 2 or n_grows < 2:
            group_entries.append(([], None))
            continue
        try:
            algo = desbordante.dc.algorithms.FastADC()
            algo.load_data(table=gf)
            algo.execute(
                evidence_threshold=float(config.dc_g1_max),
                allow_cross_columns=True,
                shard_length=min(_DEFAULT_SHARD, n_grows),
            )
            raw_dcs = [str(d) for d in algo.get_dcs()]
        except Exception:
            raw_dcs = []
        all_raw_count += len(raw_dcs)
        verifier = _DCVerifier(gf, n_grows) if n_grows <= _DC_VERIFY_MAX_ROWS else None
        group_entries.append((raw_dcs, verifier))

    # Post-filter all DCs across groups
    do_verify = all(v is not None for _, v in group_entries if _)
    rules: list[Level1Rule] = []
    seen: set = set()

    for raw_dcs, verifier in group_entries:
        for dc_str in raw_dcs:
            preds = _parse_dc(dc_str)
            if preds is None:
                continue
            if len(preds) > config.dc_max_predicates:
                continue
            if _is_tautology(preds):
                continue
            if _violates_restriction(preds, col_type, group_of):
                continue
            eq_key = _fd_equivalent_key(preds)
            if eq_key is not None and eq_key in fd_keys:
                continue

            canon = sorted(preds, key=lambda p: p.sort_key())
            pred_strs = [p.canonical() for p in canon]
            dedup = tuple(pred_strs)
            if dedup in seen:
                continue
            seen.add(dedup)

            if verifier is not None:
                try:
                    g1 = verifier.g1(dc_str)
                except Exception:
                    g1 = float(config.dc_g1_max)
            else:
                g1 = float(config.dc_g1_max)

            rules.append(
                Level1Rule(
                    family="DC",
                    algorithm="FastADC",
                    lhs=[],
                    rhs=None,
                    predicates=pred_strs,
                    condition=None,
                    metric="g1",
                    metric_value=round(g1, 6),
                    support_rate=round(1.0 - g1, 6),
                    provenance=RuleProvenance(seed=int(seed), version=version),
                )
            )

    rules.sort(key=lambda r: (len(r.predicates), r.metric_value, r.predicates))

    notes = []
    if n_rows_sampled is not None:
        notes.append(
            f"DC downsampled from {n_rows_sampled:,} to {_DC_MAX_ROWS:,} rows "
            f"(FastADC O(n²) row cost; cap prevents hangs)."
        )
    if n_cols_dropped:
        notes.append(
            f"{n_cols_dropped} lower-priority column(s) dropped within their "
            f"group(s) (cap {_DC_MAX_COLUMNS_PER_GROUP} cols/group)."
        )
    return rules, {
        "dc_raw": all_raw_count,
        "dc_post_filter": len(rules),
        "verified": do_verify,
        "n_groups": len(groups),
        "columns_dropped": n_cols_dropped,
        "skipped": False,
        "note": "; ".join(notes) if notes else None,
    }
