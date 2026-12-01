# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: stratified three-tier deterministic row sampler.

For one ``Signal`` draw a 7-row stratified sample (3 modal conformers + 2
residual violators + 2 boundary rows) from the *raw* table, fully
deterministically given a seed, excluding masked rows from the violator tier.
This is the ``row_samples: list[RowSample]`` that ``packer.py`` packs into a
``ContextBundle``.

The three tiers exist on an arbitrary user-uploaded dataset, with *no* cross-stage
data dependency. Modal conformers and boundary rows need only LHS-combo frequencies;
the residual-violator tier is **recomputed** by grouping the (unmasked) raw frame on
the FD's LHS and finding groups with >1 distinct RHS. These are mathematically the
same ``conflicting_groups`` Level 1 reports, so the sampler never reads ``afdraw.json``.

Flagged rows (pre-existing issues, Stage 2) are excluded from the residual
tier specifically: including them would leak known-bad data to the oracle. The
genuine *unflagged* exceptions are exactly the real-world ambiguity the LLM
should reason about.
"""

from __future__ import annotations

import bisect
import hashlib
import heapq
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from verity_builder.level2.schemas import Level2Config, RowSample, Signal

logger = logging.getLogger(__name__)


def select_samples(
    signal: Signal,
    df: pd.DataFrame,
    table_path: str | Path,
    masked_rows: set[int],
    config: Level2Config,
    rng_seed: int,
) -> list[RowSample]:
    """Deterministic 3+2+2 stratified draw for one signal.

    ``df`` is the *projected* selection frame: only the signal's LHS+RHS columns
    are needed to choose rows, and its index is the 0-based physical row id
    (matching the mask writer's ``row_id``). The chosen rows' *full* content is
    read from ``table_path`` on demand via :func:`_fetch_rows_full`, so the wide
    raw table is never materialised — that full load, plus the all-group
    ``groupby.groups`` materialisation, would hang sampling on large tables.

    Degrades gracefully for single-column / non-FD signals and for signals with
    < 7 eligible rows.
    """
    rng = np.random.default_rng(_per_signal_seed(rng_seed, signal.signal_id))
    triples = _select_triples(signal, df, masked_rows, config, rng)
    if not triples:
        return []
    full = _fetch_rows_full(table_path, [rid for rid, _t, _n in triples])
    return [_row_to_sample(full, rid, tier, note) for rid, tier, note in triples]


def _select_triples(
    signal: Signal,
    df: pd.DataFrame,
    masked_rows: set[int],
    config: Level2Config,
    rng: np.random.Generator,
) -> list[tuple]:
    """Choose the (row_id, tier, note) triples for one signal from ``df``.

    Holds every row-selection rule (the part that must stay byte-identical); the
    caller turns the chosen ids into ``RowSample``s by reading the full rows.
    """
    # Defensive: masked ids that fall outside this frame are ignored.
    masked = {r for r in masked_rows if r in df.index}

    lhs = list(signal.lhs)
    rhs = signal.rhs
    lhs_present = bool(lhs) and all(c in df.columns for c in lhs)
    rhs_present = rhs is not None and rhs in df.columns

    # Branch on signal shape: the 3-tier FD draw only makes sense with LHS->RHS
    # structure. Single-column L0 / pure DC signals fall back.
    if not lhs_present or not rhs_present:
        return _fallback_single_column(df, signal, config, rng)

    freqs = _group_freqs(df, lhs)

    used: set = set()
    triples: list[tuple] = []

    modal = _modal_rows(df, lhs, rhs, freqs, config.sample_modal, used)
    for rid, note in modal:
        used.add(rid)
        triples.append((rid, "modal", note))
    if len(modal) < config.sample_modal:
        logger.info(
            "select_samples[%s]: modal tier under-filled (%d/%d)",
            signal.signal_id,
            len(modal),
            config.sample_modal,
        )

    residual = _residual_violator_rows(df, lhs, rhs, masked, config.sample_residual, used)
    for rid, note in residual:
        used.add(rid)
        triples.append((rid, "residual", note))
    if len(residual) < config.sample_residual:
        logger.info(
            "select_samples[%s]: residual tier under-filled (%d/%d) — exact FD or all violators masked",
            signal.signal_id,
            len(residual),
            config.sample_residual,
        )

    boundary = _boundary_rows(df, lhs, freqs, config.boundary_lhs_max_freq, config.sample_boundary, used)
    for rid, note in boundary:
        used.add(rid)
        triples.append((rid, "boundary", note))
    if len(boundary) < config.sample_boundary:
        logger.info(
            "select_samples[%s]: boundary tier under-filled (%d/%d)",
            signal.signal_id,
            len(boundary),
            config.sample_boundary,
        )

    return triples


def _per_signal_seed(rng_seed: int, signal_id: str) -> int:
    """Return a per-signal seed so each signal samples independently yet reproducibly.

    Adding or removing one signal does not change another signal's draw.
    """
    digest = hashlib.sha256(f"{rng_seed}|{signal_id}".encode()).digest()[:8]
    return int.from_bytes(digest, "big")


# Sentinel standing in for NaN/NaT/None inside a combo key, so combos that
# contain nulls become hashable, comparable dict keys (NaN != NaN otherwise).
_NA_KEY = object()


def _norm_key(combo: Any) -> Any:
    """Normalise a group key (scalar or tuple) into a NaN-safe, hashable key."""
    if isinstance(combo, tuple):
        return tuple(_NA_KEY if _is_na(v) else v for v in combo)
    return _NA_KEY if _is_na(combo) else combo


def _groupby_lhs(df: pd.DataFrame, lhs: list[str]) -> Any:
    """Group ``df`` by the LHS columns.

    Single-column LHS groups by the scalar column name so
    ``.groups`` keys stay scalars (matching ``.size().index``) — grouping by a
    one-element list makes future pandas emit 1-tuple keys, which would break
    the combo→rows lookup.
    """
    by = lhs[0] if len(lhs) == 1 else lhs
    return df.groupby(by, dropna=False, sort=False)


def _group_freqs(df: pd.DataFrame, lhs: list[str]) -> pd.Series:
    """LHS-combo → count, ordered by (-count, combo ascending).

    Only the frequency table is built (one vectorised ``groupby().size()``); the
    rows for the handful of combos a tier actually consumes are fetched lazily by
    :func:`_rows_for_combo`. Building ``groupby(...).groups`` instead would create an
    Index object for *every* group — millions of them for a high-cardinality LHS over a
    large table — which can hang sampling.
    """
    sizes = _groupby_lhs(df, lhs).size()
    return sizes.sort_index().sort_values(kind="stable", ascending=False)  # pyright: ignore[reportCallIssue]


def _rows_for_combo(df: pd.DataFrame, lhs: list[str], norm_combo: Any) -> pd.Index:
    """Row labels of one LHS combo — same membership as ``groupby(dropna=False)``.

    A boolean mask (NaN matched via ``isna``, matching ``dropna=False`` grouping)
    replaces the all-group ``.groups`` dict, so only the consumed combos cost an
    O(rows) scan. ``norm_combo`` is a :func:`_norm_key` value (``_NA_KEY`` standing
    in for nulls).
    """
    vals = norm_combo if isinstance(norm_combo, tuple) else (norm_combo,)
    mask = None
    for col, v in zip(lhs, vals):
        m = df[col].isna() if v is _NA_KEY else df[col].eq(v)
        mask = m if mask is None else (mask & m)
    return df.index[mask.to_numpy()]  # pyright: ignore[reportOptionalMemberAccess]


def _mode_value(series: pd.Series) -> Any:
    """Deterministic mode: highest count, ties broken by sorted value order."""
    counts = series.value_counts(dropna=False)
    if counts.empty:
        return None
    top = counts.max()
    tied = sorted([v for v, c in counts.items() if c == top], key=lambda x: str(x))
    return tied[0]


def _residual_group_mode(sub: pd.Series, rhs: str) -> Any:
    """Return the group's RHS mode for the residual tier.

    Highest count wins; ties are broken by ascending ``astype(str)`` of the value, with *nulls last*.

    Nulls sort last because ``Series.astype(str)`` leaves them as NaN, which
    ``sort_values`` orders last (unlike ``_mode_value``'s ``str(nan) == "nan"``
    lexical key). The returned scalar is a Python scalar (via ``tolist``), so its
    ``repr`` in the note is ``43.0``/``'q'``, not ``np.float64(43.0)``.
    """
    counts = sub.to_frame(rhs).groupby(rhs, dropna=False, sort=False).size()
    counts = counts.rename("_cnt").reset_index()  # pyright: ignore[reportCallIssue, reportArgumentType]
    counts["_s"] = counts[rhs].astype(str)
    counts = counts.sort_values(["_cnt", "_s"], ascending=[False, True], kind="stable")
    return counts[rhs].tolist()[0]


# Tier 1 — modal conformers
def _modal_rows(df: Any, lhs: list[str], rhs: Any, freqs: pd.Series, k: int, exclude: set) -> list[tuple]:
    """Pick one conformer (RHS == group mode) per top-5 LHS combo, round-robin, until k rows are gathered.

    Combos are taken in frequency order, and the lowest row id first within each.
    """
    # Iterate (combo, count) pairs directly — never re-look-up freqs[combo], which
    # raises KeyError when the combo contains NaN (NaN != NaN in index lookups).
    top = list(freqs.head(5).items())
    queues: list[tuple] = []  # (combo, count, [sorted candidate row ids])
    for combo, count in top:
        rows = _rows_for_combo(df, lhs, _norm_key(combo))
        if len(rows) == 0:
            continue
        sub = df.loc[rows, rhs]
        mode = _mode_value(sub)
        # Vectorised RHS == mode (NaN == NaN treated equal, matching _eq_or_nan).
        conf_mask = sub.eq(mode) | (sub.isna() & pd.isna(mode))
        conformers = [r for r in sorted(rows[conf_mask.to_numpy()]) if r not in exclude]
        if conformers:
            queues.append((combo, int(count), conformers))

    picked: list[tuple] = []
    cursor = 0
    seen: set = set(exclude)
    while len(picked) < k and queues:
        combo, count, q = queues[cursor % len(queues)]
        rid = None
        while q:
            cand = q.pop(0)
            if cand not in seen:
                rid = cand
                break
        if rid is not None:
            seen.add(rid)
            picked.append((rid, f"modal: LHS freq={count}, RHS==mode"))
        cursor += 1
        # drop exhausted queues to avoid spinning forever
        queues = [(c, n, qq) for (c, n, qq) in queues if qq]
        if not queues:
            break
    return picked[:k]


# Tier 2 — residual violators (recomputed on the raw frame, masked excluded)
def _residual_violator_rows(df: Any, lhs: list[str], rhs: Any, masked_rows: set, k: int, exclude: set) -> list[tuple]:
    # Return early when the RHS is part of the determinant (e.g. X,Y -> X): RHS is
    # constant within every LHS group, so no group can have a violator, and the
    # groupby below would fail on reset_index() with a duplicate key column.
    if rhs in lhs:
        return []

    # Project to LHS+RHS only: the residual logic never reads other columns
    # (the row note reads RHS via ``df.at`` below), so this avoids copying a wide
    # frame per signal. A boolean mask replaces ``index.difference`` — order is
    # irrelevant since every per-group result is re-sorted by row id downstream.
    proj = df[list(dict.fromkeys([*lhs, rhs]))]
    unmasked = proj[~proj.index.isin(list(masked_rows))] if masked_rows else proj
    if unmasked.empty:
        return []

    # Derive size + RHS-nunique from the SAME groupby (one vectorised pass each)
    # so their group order is identical; pair them by position. Violating groups
    # have > 1 distinct RHS. No ``.groups``/``.indices`` dict is built for the
    # (potentially millions of) groups — only the few groups the round-robin
    # consumes have their rows fetched, below.
    grouped = _groupby_lhs(unmasked, lhs)
    sizes = grouped.size()
    nuniq = grouped[rhs].nunique(dropna=False)
    # Take the violating groups in (-size, str(combo)) order, ties by group order (the
    # ``idx`` term makes nsmallest match a stable sort). The round-robin below drops each
    # exhausted queue after popping it, so with single-row queues it reads sorted indices
    # 0, 2, 4, ... and can touch about 2*k leading non-empty queues. ``target`` builds
    # that many; ``want`` over-fetches past the <=len(exclude) groups the shared ``used``
    # set may empty.
    target = 2 * k + 2
    want = target + len(exclude) + 1
    candidates = (
        (int(size), int(ndist), combo, idx)
        for idx, (combo, size, ndist) in enumerate(zip(sizes.index, sizes.to_numpy(), nuniq.to_numpy()))
        if int(ndist) > 1
    )
    violating = heapq.nsmallest(want, candidates, key=lambda c: (-c[0], str(c[2]), c[3]))

    queues: list[tuple] = []
    for _size, n_distinct, combo, _idx in violating:
        if len(queues) >= target:
            break
        rows = _rows_for_combo(unmasked, lhs, _norm_key(combo))
        if len(rows) == 0:
            continue
        # Per-group RHS mode (computed only for the consumed groups).
        sub = unmasked.loc[rows, rhs]
        mode = _residual_group_mode(sub, rhs)
        vals = sub.to_numpy()
        rids = rows.to_numpy()
        # RHS != mode with NaN == NaN treated equal: when the mode is NaN only
        # non-NaN rows violate; otherwise NaN rows (NaN != mode) do violate.
        viol = ~pd.isna(vals) if _is_na(mode) else (vals != mode)
        members = [r for r in sorted(rids[viol]) if r not in exclude]
        # Carry the note ingredients (n_distinct, mode) rather than formatting a
        # string for every violator: only the k picked rows need a note. The
        # note's per-row RHS value is read via df.at at pick time.
        if members:
            queues.append((n_distinct, mode, members))

    picked: list[tuple] = []
    seen: set = set(exclude)
    cursor = 0
    while len(picked) < k and queues:
        n_distinct, mode, q = queues[cursor % len(queues)]
        rid = None
        while q:
            cand = q.pop(0)
            if cand not in seen:
                rid = cand
                break
        if rid is not None:
            seen.add(rid)
            note = (
                f"residual violator: group has {n_distinct} "
                f"distinct RHS, this row RHS={df.at[rid, rhs]!r} != group mode {mode!r}"
            )
            picked.append((rid, note))
        cursor += 1
        # Drop queues whose member list is now exhausted (qq[2]); the tuple
        # itself is always truthy, so test the member list explicitly.
        queues = [qq for qq in queues if qq[2]]
        if not queues:
            break
    return picked[:k]


# Tier 3 — boundary rows (rare LHS combos)
def _boundary_rows(df: Any, lhs: list[str], freqs: Any, max_freq: int, k: int, exclude: set) -> list[tuple]:
    """Pick one row per rare LHS combo (freq <= max_freq), lowest row id first.

    Rows come from distinct rare combos when possible.
    """
    # Take only the first few rare combos in (count, str(combo)) order, ties by group
    # order (the ``idx`` term makes nsmallest match a stable sort), so no all-rare list
    # is sorted on a high-cardinality LHS. The round-robin below drops each exhausted
    # queue after popping it, so with single-row queues it reads sorted indices 0, 2,
    # 4, ... and can touch about 2*k leading non-empty queues. ``target`` builds that
    # many; ``want`` over-fetches past the <=len(exclude) combos the shared ``used`` set
    # may empty.
    rare_series = freqs[freqs <= max_freq]
    target = 2 * k + 2
    want = target + len(exclude) + 1
    rare = heapq.nsmallest(
        want,
        ((int(count), combo, idx) for idx, (combo, count) in enumerate(rare_series.items())),
        key=lambda c: (c[0], str(c[1]), c[2]),
    )

    queues: list[tuple] = []
    for count, combo, _idx in rare:
        if len(queues) >= target:
            break
        rows = [r for r in sorted(_rows_for_combo(df, lhs, _norm_key(combo))) if r not in exclude]
        if rows:
            queues.append((count, max_freq, rows))

    picked: list[tuple] = []
    seen: set = set(exclude)
    cursor = 0
    while len(picked) < k and queues:
        count, mf, q = queues[cursor % len(queues)]
        rid = None
        while q:
            cand = q.pop(0)
            if cand not in seen:
                rid = cand
                break
        if rid is not None:
            seen.add(rid)
            picked.append((rid, f"boundary: LHS combo freq={count} (<= {mf})"))
        cursor += 1
        queues = [(c, m, qq) for (c, m, qq) in queues if qq]
        if not queues:
            break
    return picked[:k]


def _fallback_single_column(df: Any, signal: Signal, config: Level2Config, rng: np.random.Generator) -> list[tuple]:
    """Draw quantile- and extreme-stratified rows on signal.rhs for single-column L0 signals.

    These signals have no LHS->RHS structure. Keeps the 3/2/2 tier vocabulary. Returns
    (row_id, tier, note) triples; the full row content is read by the caller.
    """
    col = signal.rhs
    if col is None or col not in df.columns:
        logger.info(
            "select_samples[%s]: no LHS structure and rhs %r absent — empty sample",
            signal.signal_id,
            col,
        )
        return []

    series = df[col].dropna()
    if series.empty:
        logger.info("select_samples[%s]: column %r all-null — empty sample", signal.signal_id, col)
        return []

    triples: list[tuple] = []
    used: set = set()

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        order_ids = list(series.sort_values(kind="stable").index)
        min_id, max_id = order_ids[0], order_ids[-1]

        # Reserve the extreme/near-extreme rows first so the interior quantile
        # picks (p5/p95 sit close to the extremes) cannot starve those tiers.
        boundary_targets = [(min_id, "min"), (max_id, "max")]
        residual_targets = [
            (order_ids[1] if len(order_ids) > 1 else None, "near-min"),
            (order_ids[-2] if len(order_ids) > 1 else None, "near-max"),
        ]
        for rid, label in boundary_targets:
            if rid is not None and rid not in used:
                used.add(rid)
                triples.append((rid, "boundary", f"extreme: {label}={series[rid]}"))
        for rid, label in residual_targets:
            if rid is not None and rid not in used:
                used.add(rid)
                triples.append((rid, "residual", f"{label}={series[rid]}"))

        # modal: interior rows nearest p5 / p50 / p95 (from whatever remains)
        for q in (0.05, 0.50, 0.95):
            target = series.quantile(q)
            cand = (series - target).abs().sort_values(kind="stable")
            for rid in cand.index:
                if rid not in used:
                    used.add(rid)
                    triples.append((rid, "modal", f"quantile p{int(q * 100)} (~{target})"))
                    break
    else:
        counts = series.value_counts()
        modes = list(counts.index[: config.sample_modal])
        rares = [v for v, c in counts.items() if c <= config.boundary_lhs_max_freq]
        rares = sorted(rares, key=lambda x: (counts[x], str(x)))[: config.sample_boundary]

        for val in modes:
            rows = [r for r in sorted(series.index[series == val]) if r not in used]
            if rows:
                used.add(rows[0])
                triples.append((rows[0], "modal", f"top mode: {col}={val!r}"))
        for val in rares:
            rows = [r for r in sorted(series.index[series == val]) if r not in used]
            if rows:
                used.add(rows[0])
                triples.append((rows[0], "boundary", f"rare category: {col}={val!r}"))
        # categorical fallback has no residual tier by design (0 expected)
        logger.info(
            "select_samples[%s]: categorical single-column fallback (0 residual rows expected)", signal.signal_id
        )

    return triples


def _fetch_rows_full(table_path: str | Path, row_ids: list) -> pd.DataFrame:
    """Read only the picked rows' *full* content, addressed by physical position.

    Row ids are 0-based physical row numbers (the mask writer's ``row_id`` and a
    plain ``read_parquet``'s RangeIndex). We map each id to its Parquet row group
    via footer metadata (no data read) and read only the row groups that contain
    a picked row, so the wide table is never fully materialised. Returns a frame
    indexed by row id.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    want = sorted({int(r) for r in row_ids})
    if not want:
        return pd.DataFrame()

    pf = pq.ParquetFile(table_path)
    md = pf.metadata
    starts: list[int] = []
    acc = 0
    for i in range(md.num_row_groups):
        starts.append(acc)
        acc += md.row_group(i).num_rows

    by_rg: dict[int, list[int]] = {}
    for rid in want:
        rg = bisect.bisect_right(starts, rid) - 1
        by_rg.setdefault(rg, []).append(rid)

    frames: list[pd.DataFrame] = []
    for rg, ids in by_rg.items():
        base = starts[rg]
        local = pa.array([r - base for r in ids], type=pa.int64())
        sub = pf.read_row_group(rg).take(local).to_pandas()
        sub.index = pd.Index(ids, dtype="int64")
        frames.append(sub)
    return pd.concat(frames) if len(frames) > 1 else frames[0]


def _py(value: Any) -> Any:
    """Convert a numpy scalar to the equivalent Python scalar, as ``Series.tolist`` does.

    Other values pass through unchanged.
    """
    return value.item() if isinstance(value, np.generic) else value


def _row_to_sample(df: pd.DataFrame, row_id: Any, tier: str, note: str) -> RowSample:
    raw = df.loc[row_id].to_dict()
    row = {str(k): _jsonify(v) for k, v in raw.items()}
    return RowSample(tier=tier, row=row, note=note)  # pyright: ignore[reportArgumentType]


def _jsonify(value: Any) -> Any:
    """NaN -> None; numpy scalars -> python; timestamps/bytes -> str."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _eq_or_nan(a: Any, b: Any) -> bool:
    """Compare values, treating NaN == NaN as True.

    This keeps mode and group membership well-defined for null RHS values.
    """
    a_na = _is_na(a)
    b_na = _is_na(b)
    if a_na or b_na:
        return a_na and b_na
    return a == b


def _is_na(v: Any) -> bool:
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False
