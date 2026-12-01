# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 1.4 — Relationship & Dependency Profiler.

Discovers structural and statistical relationships between columns and tables:
functional dependencies (FDs), candidate foreign keys, numeric and categorical
association measures, linear combinations, and ordering pairs.

Design choices:
- TANE-lite FD discovery restricted to LHS ≤ 2 for tractability (Huhtala et al. 1999).
- Cramér's V is bias-corrected (Bergsma & Wicher 2013) to avoid upward bias at small n.
- OLS linear-combination detection seeded from GlobalSeed.derive("ols"); top-5 Pearson
  sources per target; slice capped at 100k rows.
- Name similarity for FK candidates: normalised Levenshtein + _id suffix boost.
- All pair enumerations are alphabetical for determinism.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

_log = logging.getLogger(__name__)
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.core.determinism import GlobalSeed
from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.profiling import sampling

_MAX_PAIR_BUDGET = 5_000
_OLS_MAX_ROWS = 100_000
# Deterministic row cap for the Level-0 statistical passes (FD / numeric /
# categorical). These are candidate-generation passes re-validated downstream
# at ≥98% support, so estimating on a seeded sample of very large tables yields
# the same candidates at a fraction of the cost. Tables at or below the cap are
# never sampled. 0 disables the cap.
_PROFILE_MAX_ROWS = 50_000
_NUMERIC_NULL_RATE_MAX = 0.2
_PEARSON_THRESHOLD = 0.7
_CRAMERS_V_THRESHOLD = 0.5
_FD_NOISY_MIN = 0.95
_FD_NEAR_DET_MIN = 0.99
_FK_NAME_SIM_MIN = 0.4
_FK_COMBINED_MIN = 0.7
_LINEAR_R2_MIN = 0.95
_LINEAR_MIN_SOURCES = 2
_LINEAR_MAX_SOURCES = 5

# Inclusion-dependency (IND) discovery — cross-table unary INDs (the formal
# basis of foreign keys). Discovered with Desbordante's Spider (an O(n log n)
# sort-merge algorithm that finds *all* unary INDs across every table in one
# pass) used purely as a fast candidate generator; each candidate is then
# re-scored exactly in pyarrow with null-dropped containment, so the recorded
# ``error`` matches the FK ``containment_score`` byte-for-byte and the result is
# fully deterministic regardless of Spider's internal threading/ordering.
_IND_MAX_ERROR = 0.0  # accept exact INDs only by default (FK basis)
_IND_MIN_DISTINCT = 2  # ignore near-constant dependent columns (noise)
_IND_MAX_TOTAL_COLUMNS = 300  # efficiency guard on the Spider column space
_IND_SPIDER_ERROR_SLACK = 0.5  # Spider counts NULLs against error; widen its
# bound so true (null-dropped) INDs still surface
_IND_NULL_SENTINEL = "\x00NULL\x00"  # placeholder Spider's pandas adapter accepts
_IND_DTYPES = ("string", "int64", "int32")  # FK-relevant dtypes (never floats)
_IND_KEYLIKE_TOKENS = ("id", "key", "code", "ref", "fk", "no", "num")


def _levenshtein(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def _name_similarity(c1: str, c2: str) -> float:
    """1 - normalised_levenshtein, plus suffix boost for _id patterns."""
    c1l, c2l = c1.lower(), c2.lower()
    max_len = max(len(c1l), len(c2l), 1)
    base = 1.0 - _levenshtein(c1l, c2l) / max_len

    boost = 0.0
    for a, b in [(c1l, c2l), (c2l, c1l)]:
        if a.endswith("_id") and b == a[:-3]:
            boost = 0.2
            break
        if a.endswith("id") and b == a[:-2]:
            boost = 0.1
            break
    return min(1.0, base + boost)


def _dtypes_compatible(dt1: str, dt2: str) -> bool:
    if dt1 == dt2:
        return True
    return {dt1, dt2} <= {"string", "int64", "int32"}


def _distinct_value_getter(parquet_path: Path) -> Callable[[str], pa.Array]:
    """Memoised exact distinct-value lookup for one table's columns.

    FK and IND discovery only ever need each column's null-dropped distinct
    value set (containment), never the full row sequence. Computing it lazily
    via DuckDB streaming — and caching per column — keeps containment scores
    exact while bounding memory to the distinct sets actually compared, instead
    of holding every full table in RAM at once.
    """
    cache: dict[str, pa.Array] = {}

    def get(col: str) -> pa.Array:
        arr = cache.get(col)
        if arr is None:
            arr = sampling.column_distinct(parquet_path, col)
            cache[col] = arr
        return arr

    return get


def _compute_fd(
    df: pd.DataFrame,
    lhs_cols: list[str],
    rhs_col: str,
) -> dict[str, Any] | None:
    """Compute one (lhs → rhs) FD. Returns None if below noisy threshold."""
    all_cols = lhs_cols + [rhs_col]
    mask = df[all_cols].notna().all(axis=1)
    sub = df.loc[mask, all_cols].copy()
    n_valid = len(sub)
    if n_valid == 0:
        return None

    # Single grouped aggregation: distinct RHS values + row count per LHS group.
    # Deterministic rows = total rows in groups whose RHS is single-valued.
    # (Avoids an O(n) merge back onto every row.)
    grp = sub.groupby(lhs_cols, sort=False)[rhs_col].agg(["nunique", "size"])
    nu = grp["nunique"]
    n_groups = len(grp)
    conflicting = int((nu > 1).sum())
    n_det = int(grp.loc[nu == 1, "size"].sum())

    support_rate = n_det / n_valid
    if support_rate < _FD_NOISY_MIN:
        return None

    tag = (
        "deterministic"
        if support_rate >= 1.0
        else "near_deterministic"
        if support_rate >= _FD_NEAR_DET_MIN
        else "noisy"
    )
    return {
        "lhs": lhs_cols,
        "rhs": rhs_col,
        "support_rate": round(support_rate, 6),
        "n_groups": n_groups,
        "conflicting_groups": conflicting,
        "tag": tag,
    }


def _profile_fds(
    arrow_table: pa.Table,
    structural: dict[str, Any],
) -> list[dict[str, Any]]:
    """TANE-lite FD discovery, LHS ≤ 2, budget ≤ _MAX_PAIR_BUDGET."""
    col_names = sorted(arrow_table.schema.names)
    cols_data = structural.get("columns", {})
    N = len(col_names)

    candidate_pks: set[str] = {c for c, d in cols_data.items() if d.get("is_candidate_pk", False)}
    composite_pk_sets = [frozenset(pair) for pair in structural.get("candidate_keys", {}).get("composite_pairs", [])]
    pk_sets = [frozenset([c]) for c in candidate_pks] + composite_pk_sets

    budget = min(N + N * (N - 1) // 2, _MAX_PAIR_BUDGET)
    # For wide tables, restrict LHS pool to low/medium cardinality columns
    lhs_pool = (
        [c for c in col_names if cols_data.get(c, {}).get("cardinality_class") in ("low", "medium")]
        if N > 50
        else col_names
    )
    if not lhs_pool:
        return []

    df = arrow_table.to_pandas()
    fds: list[dict[str, Any]] = []
    pair_count = 0

    for lhs_col in sorted(lhs_pool):
        if pair_count >= budget:
            break
        lhs_set = frozenset([lhs_col])
        # Drop FDs trivially implied: lhs contains (is superset of) a candidate PK
        if any(pk <= lhs_set for pk in pk_sets):
            continue
        for rhs_col in sorted(col_names):
            if rhs_col == lhs_col or pair_count >= budget:
                break
            fd = _compute_fd(df, [lhs_col], rhs_col)
            if fd is not None:
                fds.append(fd)
            pair_count += 1

    for lhs_pair in combinations(sorted(lhs_pool), 2):
        if pair_count >= budget:
            break
        lhs_set = frozenset(lhs_pair)
        if any(pk <= lhs_set for pk in pk_sets):
            continue
        for rhs_col in sorted(col_names):
            if rhs_col in lhs_pair or pair_count >= budget:
                break
            fd = _compute_fd(df, list(lhs_pair), rhs_col)
            if fd is not None:
                fds.append(fd)
            pair_count += 1

    return fds


def _profile_fks(
    tables_info: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Discover candidate FKs across all table pairs."""
    table_ids = sorted(tables_info.keys())
    result: dict[str, list] = {tid: [] for tid in table_ids}

    if len(table_ids) < 2:
        return result

    for t1_id, t2_id in combinations(table_ids, 2):
        t1_struct = tables_info[t1_id]["structural"]
        t2_struct = tables_info[t2_id]["structural"]
        t1_distinct = tables_info[t1_id]["distinct"]
        t2_distinct = tables_info[t2_id]["distinct"]

        t1_cols = sorted(t1_struct.get("columns", {}).keys())
        t2_cols = sorted(t2_struct.get("columns", {}).keys())

        for c1 in t1_cols:
            for c2 in t2_cols:
                sim = _name_similarity(c1, c2)
                if sim < _FK_NAME_SIM_MIN:
                    continue

                d1 = t1_struct["columns"][c1]
                d2 = t2_struct["columns"][c2]

                if not _dtypes_compatible(
                    d1.get("physical_dtype", ""),
                    d2.get("physical_dtype", ""),
                ):
                    continue

                try:
                    v1 = t1_distinct(c1)
                    v2 = t2_distinct(c2)
                except Exception:
                    continue

                if len(v1) == 0 or len(v2) == 0:
                    continue

                c1_is_pk = d1.get("is_candidate_pk", False)
                c2_is_pk = d2.get("is_candidate_pk", False)

                def _try(
                    from_tid: str,
                    from_col: str,
                    to_tid: str,
                    to_col: str,
                    fv: pa.Array,
                    tv: pa.Array,
                    res: dict[str, list[dict[str, Any]]],
                ) -> None:
                    try:
                        cont = int(pc.sum(pc.is_in(fv, value_set=tv)).as_py()) / len(fv)  # pyright: ignore[reportAttributeAccessIssue]
                    except Exception:
                        return
                    combined = 0.5 * sim + 0.5 * cont
                    if combined >= _FK_COMBINED_MIN:
                        res[from_tid].append(
                            {
                                "from_table": from_tid,
                                "from_col": from_col,
                                "to_table": to_tid,
                                "to_col": to_col,
                                "containment_score": round(cont, 6),
                                "name_similarity": round(sim, 6),
                                "combined_score": round(combined, 6),
                            }
                        )

                if c1_is_pk and c2_is_pk:
                    _try(t1_id, c1, t2_id, c2, v1, v2, result)
                    _try(t2_id, c2, t1_id, c1, v2, v1, result)
                elif c2_is_pk:
                    _try(t1_id, c1, t2_id, c2, v1, v2, result)
                elif c1_is_pk:
                    _try(t2_id, c2, t1_id, c1, v2, v1, result)
                else:
                    c1_dc = d1.get("distinct_count", 0)
                    c1_rc = d1.get("row_count", 1)
                    c2_dc = d2.get("distinct_count", 0)
                    c2_rc = d2.get("row_count", 1)
                    if c1_dc < c1_rc:
                        _try(t1_id, c1, t2_id, c2, v1, v2, result)
                    elif c2_dc < c2_rc:
                        _try(t2_id, c2, t1_id, c1, v2, v1, result)
                    else:
                        _try(t1_id, c1, t2_id, c2, v1, v2, result)

    return result


def _ind_eligible_columns(structural: dict[str, Any]) -> list[str]:
    """Columns worth testing for an inclusion dependency, sorted by name.

    Restricted to FK-relevant dtypes (string / integer — never floats) and
    non-empty columns. Sorting makes the Spider column→index mapping stable.
    """
    cols = structural.get("columns", {})
    return [
        c
        for c in sorted(cols)
        if cols.get(c, {}).get("physical_dtype") in _IND_DTYPES and float(cols.get(c, {}).get("null_rate", 1.0)) < 1.0
    ]


def _ind_keylike(structural: dict[str, Any], col: str) -> bool:
    """True for candidate PKs or columns whose name looks like a key/id."""
    cd = structural.get("columns", {}).get(col, {})
    if cd.get("is_candidate_pk"):
        return True
    tokens = {t for t in col.lower().replace("-", "_").replace(".", "_").split("_") if t}
    return bool(tokens & set(_IND_KEYLIKE_TOKENS))


def _ind_string_frame(get: Callable[[str], pa.Array], col_names: list[str]) -> pd.DataFrame:
    """String-coerce each column's DISTINCT values for Spider's pandas adapter.

    Spider tests value-set containment, so a column's distinct values are
    sufficient to propose IND candidates (and every proposal is re-verified
    exactly downstream). Building the frame from distinct values — instead of
    every row — is what keeps a 31M-row table from being fully materialised.
    Columns of differing distinct-counts are right-padded; Spider's adapter
    rejects ``None``, so NULLs/pads become a sentinel that never collides with
    real data and only (harmlessly) inflates Spider's over-estimated error.
    """
    import pandas as pd

    per_col = {c: get(c).to_pylist() for c in col_names}
    maxlen = max((len(v) for v in per_col.values()), default=0)
    data = {c: v + [None] * (maxlen - len(v)) for c, v in per_col.items()}
    df = pd.DataFrame(data, columns=list(col_names))
    coerced = df.astype("string")
    coerced = coerced.where(coerced.notna(), _IND_NULL_SENTINEL)
    return coerced.astype(str)


def _verify_ind(
    from_distinct: Callable[[str], pa.Array],
    from_col: str,
    to_distinct: Callable[[str], pa.Array],
    to_col: str,
    from_tid: str,
    to_tid: str,
    min_distinct: int,
    max_error: float,
) -> dict[str, Any] | None:
    """Exactly score a candidate IND ``from_col ⊆ to_col`` in pyarrow.

    Uses the same null-dropped distinct-value containment as ``_profile_fks`` so
    an IND's ``error`` and a candidate FK's ``containment_score`` agree exactly.
    Returns None when the dependent column is near-constant or the error exceeds
    ``max_error``.
    """
    try:
        from_vals = from_distinct(from_col)
        to_vals = to_distinct(to_col)
    except Exception:
        return None
    n = len(from_vals)
    if n < min_distinct or len(to_vals) == 0:
        return None
    try:
        contained = int(pc.sum(pc.is_in(from_vals, value_set=to_vals)).as_py())  # pyright: ignore[reportAttributeAccessIssue]
    except Exception:
        return None
    coverage = contained / n
    error = 1.0 - coverage
    if error > max_error + 1e-9:
        return None
    return {
        "from_table": from_tid,
        "from_col": from_col,
        "to_table": to_tid,
        "to_col": to_col,
        "n_distinct": n,
        "coverage": round(coverage, 6),
        "error": round(error, 6),
        "exact": error <= 1e-9,
    }


def _profile_inds(
    tables_info: dict[str, dict[str, Any]],
    *,
    max_error: float = _IND_MAX_ERROR,
    min_distinct: int = _IND_MIN_DISTINCT,
    threads: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Discover cross-table unary inclusion dependencies, stored per "from" table.

    Spider runs once over every eligible column of every table (a single sort-
    merge pass — far cheaper than enumerating column pairs) to propose candidate
    INDs; each proposal is then verified exactly in pyarrow. Cross-table only:
    within-table inclusions are skipped (that is the cross-dataset relationship
    the FK story is about). Returns ``{from_table: [ind, …]}`` with empty lists
    when discovery is unavailable or finds nothing — never raises.
    """
    table_ids = sorted(tables_info.keys())
    result: dict[str, list] = {tid: [] for tid in table_ids}
    if len(table_ids) < 2:
        return result

    try:
        import desbordante
    except Exception:
        _log.warning("[relationship] desbordante unavailable — skipping IND discovery")
        return result

    eligible = {tid: _ind_eligible_columns(tables_info[tid]["structural"]) for tid in table_ids}
    total_cols = sum(len(v) for v in eligible.values())
    if total_cols < 2:
        return result

    # Efficiency guard: on very wide schemas restrict Spider to key-like columns
    # (candidate PKs + id/key/code-named). Logged, never silent.
    if total_cols > _IND_MAX_TOTAL_COLUMNS:
        kept = 0
        for tid in table_ids:
            struct = tables_info[tid]["structural"]
            eligible[tid] = [c for c in eligible[tid] if _ind_keylike(struct, c)]
            kept += len(eligible[tid])
        _log.warning(
            "[relationship] IND column space %d > %d — restricting to %d key-like columns for efficiency",
            total_cols,
            _IND_MAX_TOTAL_COLUMNS,
            kept,
        )

    active = [tid for tid in table_ids if eligible[tid]]
    if len(active) < 2:
        return result

    frames = []
    index_map: dict[tuple[int, int], tuple[str, str]] = {}
    for ti, tid in enumerate(active):
        cols = eligible[tid]
        frames.append(_ind_string_frame(tables_info[tid]["distinct"], cols))
        for ci, col in enumerate(cols):
            index_map[(ti, ci)] = (tid, col)

    spider_error = min(max_error + _IND_SPIDER_ERROR_SLACK, 0.8)
    try:
        algo = desbordante.ind.algorithms.Spider()
        algo.load_data(tables=frames)
        exec_kwargs: dict[str, Any] = {"error": spider_error, "is_null_equal_null": False}
        if threads:
            exec_kwargs["threads"] = threads
        algo.execute(**exec_kwargs)
        candidates = algo.get_inds()
    except Exception as exc:  # pragma: no cover - defensive (env-specific)
        _log.warning("[relationship] Spider IND discovery failed: %s", exc)
        return result

    if progress_cb is not None:
        progress_cb(f"Spider proposed {len(candidates)} IND candidate(s); verifying…")

    for dep in candidates:
        lhs, rhs = dep.get_lhs(), dep.get_rhs()
        if lhs.table_index == rhs.table_index:
            continue  # within-table inclusion — cross-dataset only
        lcols, rcols = list(lhs.column_indices), list(rhs.column_indices)
        if len(lcols) != 1 or len(rcols) != 1:
            continue  # unary INDs only
        from_tid, from_col = index_map[(lhs.table_index, lcols[0])]
        to_tid, to_col = index_map[(rhs.table_index, rcols[0])]

        d1 = tables_info[from_tid]["structural"].get("columns", {}).get(from_col, {})
        d2 = tables_info[to_tid]["structural"].get("columns", {}).get(to_col, {})
        if not _dtypes_compatible(d1.get("physical_dtype", ""), d2.get("physical_dtype", "")):
            continue

        rec = _verify_ind(
            tables_info[from_tid]["distinct"],
            from_col,
            tables_info[to_tid]["distinct"],
            to_col,
            from_tid,
            to_tid,
            min_distinct,
            max_error,
        )
        if rec is not None:
            result[from_tid].append(rec)

    for tid in result:
        result[tid].sort(key=lambda r: (r["from_col"], r["to_table"], r["to_col"]))
    return result


def _annotate_fks_with_inds(
    fk_by_table: dict[str, list[dict[str, Any]]],
    ind_by_table: dict[str, list[dict[str, Any]]],
) -> None:
    """Stamp each candidate FK with whether a discovered IND confirms it.

    A candidate FK whose exact direction appears as an inclusion dependency is
    structurally backed (every value is genuinely contained); ``ind_error`` is
    the IND's measured error. Mutates the FK records in place.
    """
    ind_index: dict[tuple, float] = {}
    for inds in ind_by_table.values():
        for r in inds:
            key = (r["from_table"], r["from_col"], r["to_table"], r["to_col"])
            ind_index[key] = r["error"]
    for fks in fk_by_table.values():
        for fk in fks:
            key = (
                fk.get("from_table"),
                fk.get("from_col"),
                fk.get("to_table"),
                fk.get("to_col"),
            )
            if key in ind_index:
                fk["ind_confirmed"] = True
                fk["ind_error"] = ind_index[key]
            else:
                fk["ind_confirmed"] = False
                fk["ind_error"] = None


def _profile_numeric_assocs(
    arrow_table: pa.Table,
    structural: dict[str, Any],
) -> list[dict[str, Any]]:
    """Pearson + Spearman for qualifying numeric column pairs."""
    try:
        from scipy.stats import pearsonr, spearmanr
    except ImportError:
        return []

    cols_data = structural.get("columns", {})
    eligible = []
    for col_name in sorted(arrow_table.schema.names):
        col_data = cols_data.get(col_name, {})
        if col_data.get("physical_dtype") not in ("float64", "float32", "int64", "int32"):
            continue
        if col_data.get("null_rate", 1.0) >= _NUMERIC_NULL_RATE_MAX:
            continue
        dist_std = col_data.get("distributional", {}).get("numeric", {}).get("std")
        if dist_std is not None and dist_std == 0.0:
            continue
        eligible.append(col_name)

    if len(eligible) < 2:
        return []

    df = arrow_table.select(eligible).to_pandas()
    assocs = []

    for col_a, col_b in combinations(eligible, 2):
        mask = df[col_a].notna() & df[col_b].notna()
        n = int(mask.sum())
        if n < 3:
            continue

        a_vals = df.loc[mask, col_a].to_numpy(dtype=float)
        b_vals = df.loc[mask, col_b].to_numpy(dtype=float)

        if np.std(a_vals) == 0 or np.std(b_vals) == 0:
            continue

        try:
            pearson = float(pearsonr(a_vals, b_vals)[0])  # pyright: ignore[reportArgumentType]
            spearman_val = spearmanr(a_vals, b_vals)[0]
            spearman = float(spearman_val) if not np.isnan(spearman_val) else 0.0  # pyright: ignore[reportArgumentType, reportCallIssue]
        except Exception:
            continue

        if abs(pearson) > _PEARSON_THRESHOLD or abs(spearman) > _PEARSON_THRESHOLD:
            assocs.append(
                {
                    "col_a": col_a,
                    "col_b": col_b,
                    "pearson": round(pearson, 6),
                    "spearman": round(spearman, 6),
                    "n": n,
                }
            )

    return assocs


def _cramers_v_corrected(chi2_stat: float, n: int, k: int, r: int) -> float:
    """Bias-corrected Cramér's V (Bergsma & Wicher 2013)."""
    if n <= 1:
        return 0.0
    phi2 = chi2_stat / n
    k_tilde = k - (k - 1) ** 2 / (n - 1)
    r_tilde = r - (r - 1) ** 2 / (n - 1)
    phi2_tilde = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    denom = min(k_tilde - 1, r_tilde - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(phi2_tilde / denom))


def _profile_categorical_assocs(
    arrow_table: pa.Table,
    structural: dict[str, Any],
) -> list[dict[str, Any]]:
    """Cramér's V (bias-corrected) for low/medium cardinality column pairs."""
    try:
        from scipy.stats import chi2_contingency
    except ImportError:
        return []

    cols_data = structural.get("columns", {})
    eligible = [
        col_name
        for col_name in sorted(arrow_table.schema.names)
        if cols_data.get(col_name, {}).get("cardinality_class") in ("low", "medium")
    ]

    if len(eligible) < 2:
        return []

    import pandas as pd

    df = arrow_table.select(eligible).to_pandas()
    assocs = []

    for col_a, col_b in combinations(eligible, 2):
        mask = df[col_a].notna() & df[col_b].notna()
        sub = df.loc[mask, [col_a, col_b]]
        n = len(sub)
        if n < 5:
            continue

        try:
            ct = pd.crosstab(sub[col_a], sub[col_b])
            chi2, p, dof, _ = chi2_contingency(ct, correction=False)
        except Exception:
            continue

        k = ct.shape[0]
        r = ct.shape[1]
        v = _cramers_v_corrected(float(chi2), n, k, r)  # pyright: ignore[reportArgumentType]

        if v > _CRAMERS_V_THRESHOLD:
            assocs.append(
                {
                    "col_a": col_a,
                    "col_b": col_b,
                    "cramers_v": round(v, 6),
                    "chi2_p_value": round(float(p), 8),  # pyright: ignore[reportArgumentType]
                    "dof": int(dof),  # pyright: ignore[reportArgumentType]
                    "n": n,
                }
            )

    return assocs


def _profile_linear_combos(
    arrow_table: pa.Table,
    structural: dict[str, Any],
    numeric_assocs: list[dict[str, Any]],
    ols_seed: int,
) -> list[dict[str, Any]]:
    """OLS linear combination detection for derived-numeric columns."""
    try:
        from sklearn.linear_model import LinearRegression
    except ImportError:
        return []

    cols_data = structural.get("columns", {})
    numeric_cols = [
        col_name
        for col_name in sorted(arrow_table.schema.names)
        if cols_data.get(col_name, {}).get("physical_dtype") in ("float64", "float32", "int64", "int32")
    ]

    if len(numeric_cols) < 3:
        return []

    # Build per-column list of high-Pearson sources, sorted by |pearson| desc
    pearson_map: dict[str, list[tuple[float, str]]] = {c: [] for c in numeric_cols}
    for a in numeric_assocs:
        if abs(a["pearson"]) > _PEARSON_THRESHOLD:
            pearson_map[a["col_a"]].append((abs(a["pearson"]), a["col_b"]))
            pearson_map[a["col_b"]].append((abs(a["pearson"]), a["col_a"]))
    for c in numeric_cols:
        pearson_map[c].sort(reverse=True)

    rng = np.random.default_rng(ols_seed)
    df = arrow_table.select(numeric_cols).to_pandas()
    combos = []

    for target in numeric_cols:
        source_candidates = [col for _, col in pearson_map[target][:_LINEAR_MAX_SOURCES]]
        if len(source_candidates) < _LINEAR_MIN_SOURCES:
            continue

        sub = df[[target] + source_candidates].dropna()
        n = len(sub)
        if n < 10:
            continue

        if n > _OLS_MAX_ROWS:
            idx = rng.choice(n, size=_OLS_MAX_ROWS, replace=False)
            sub = sub.iloc[idx]

        X = sub[source_candidates].to_numpy(dtype=float)
        y = sub[target].to_numpy(dtype=float)

        try:
            reg = LinearRegression().fit(X, y)
            r2 = float(reg.score(X, y))
        except np.linalg.LinAlgError:
            continue

        if r2 > _LINEAR_R2_MIN:
            combos.append(
                {
                    "target": target,
                    "sources": source_candidates,
                    "coefficients": [round(float(c), 6) for c in reg.coef_],
                    "intercept": round(float(reg.intercept_), 6),
                    "r_squared": round(r2, 6),
                }
            )

    return combos


def _merge_relationships_into_pack(
    pack_path: Path,
    table_id: str,
    relationships: dict[str, Any],
) -> None:
    pack = json.loads(pack_path.read_text())
    pack["tables"][table_id]["relationships"] = relationships
    pack_path.write_text(json.dumps(pack, indent=2))


# Level 1 augmentation keys merged into the relationship sub-tree.
_LEVEL1_KEYS = (
    "functional_dependencies",  # replaced with the merged FD/AFD list
    "probabilistic_dependencies",
    "denial_constraints",
    "conditional_dependencies",
    "level1_meta",
)


def _merge_augmentation(relationships: dict[str, Any], augmentation: dict[str, Any]) -> dict[str, Any]:
    """Fold the Level 1 augmentation into the relationship sub-tree.

    Replaces ``functional_dependencies`` with the merged FD/AFD list, whose rows
    keep the six TANE-lite fields, and adds the three Level 1 arrays plus
    ``level1_meta``. The other Level 0 keys are left untouched.
    """
    for key in _LEVEL1_KEYS:
        if key in augmentation:
            relationships[key] = augmentation[key]
    return relationships


class RelationshipProfiler:
    """Profile cross-column and cross-table relationships for a run.

    Parameters
    ----------
    repo:
        ArtifactRepository whose ``_root`` points to the runs directory.
    seed:
        Global pipeline seed. OLS sampling seed derived via
        ``GlobalSeed(seed).derive("ols")``.
    """

    def __init__(
        self,
        repo: ArtifactRepository,
        seed: int = 42,
        *,
        level1_enabled: bool = True,
        level1_config: Any | None = None,
        profile_max_rows: int = _PROFILE_MAX_ROWS,
        ind_enabled: bool = True,
        ind_max_error: float = _IND_MAX_ERROR,
        ind_min_distinct: int = _IND_MIN_DISTINCT,
        ind_threads: int | None = None,
    ) -> None:
        """Create the relationship profiler.

        Args:
            repo: Artefact registry of the runs.
            seed: Run seed.
            level1_enabled: Run Level 1 dependency discovery.
            level1_config: Level 1 thresholds; defaults to ``Level1Config()``.
            profile_max_rows: Row cap for profiling large tables.
            ind_enabled: Run inclusion-dependency discovery.
            ind_max_error: Error tolerance for inclusion dependencies.
            ind_min_distinct: Minimum distinct values for a column to enter IND discovery.
            ind_threads: Thread count for IND discovery.
        """
        self._repo = repo
        self._seed = seed
        self._seed_int = seed
        self._ols_seed = GlobalSeed(seed).derive("ols")
        self._profile_max_rows = profile_max_rows
        self._level1_enabled = level1_enabled
        self._ind_enabled = ind_enabled
        self._ind_max_error = ind_max_error
        self._ind_min_distinct = ind_min_distinct
        self._ind_threads = ind_threads
        # Level1Config imported lazily to avoid a hard dependency when Level 1
        # is disabled; default to the standard config.
        if level1_config is None and level1_enabled:
            from verity_builder.profiling.level1.schemas import Level1Config

            level1_config = Level1Config()
        self._level1_config = level1_config

    def _maybe_role_manifest(self, run_dir: Path, table_id: str) -> dict | None:
        """Role-manifest table block if 03_column_role_manifest.json exists.

        Usually absent at Stage 1.4 (roles are Stage 3); enrichment is
        best-effort and never trusted for determinism-critical decisions.
        """
        manifest_path = run_dir / "03_column_role_manifest.json"
        if not manifest_path.exists():
            return None
        try:
            manifest = json.loads(manifest_path.read_text())
            return manifest.get("tables", {}).get(table_id)
        except Exception:
            return None

    def profile_run(
        self,
        run_id: str,
        progress_cb: Callable[[str], None] | None = None,
    ) -> None:
        """Profile all tables and merge relationship data into 01_profiling_pack.json."""

        def _progress(msg: str) -> None:
            _log.info("[relationship] %s", msg)
            if progress_cb is not None:
                progress_cb(msg)

        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(
                f"Profiling pack not found at {pack_path}. Run the structural profiler (Step 04) first."
            )

        pack = json.loads(pack_path.read_text())

        # Give each table a lazy distinct-value getter instead of loading every
        # table into memory: cross-table FK and IND discovery needs only each
        # column's distinct values.
        tables_info: dict[str, dict[str, Any]] = {}
        all_table_ids = sorted(pack.get("tables", {}).keys())
        n_tables = len(all_table_ids)
        _progress(f"Preparing {n_tables} table(s) from parquet…")
        for table_id, table_data in pack.get("tables", {}).items():
            parquet_path = run_dir / "00_tables" / f"{table_id}.parquet"
            tables_info[table_id] = {
                "structural": table_data.get("structural", {}),
                "parquet": parquet_path,
                "distinct": _distinct_value_getter(parquet_path),
                "table_data": table_data,
            }

        # Cross-table FK candidates (stored per "from" table)
        if n_tables >= 2:
            _progress(f"Discovering cross-table foreign key candidates ({n_tables} tables)…")
        fk_by_table = _profile_fks(tables_info)

        # Cross-table inclusion dependencies (Spider + exact pyarrow scoring),
        # also stored per "from" table. INDs are the formal basis of FKs, so
        # discovered INDs are cross-referenced back onto the FK candidates.
        ind_by_table: dict[str, list[dict[str, Any]]] = {tid: [] for tid in all_table_ids}
        if n_tables >= 2 and self._ind_enabled:
            _progress(f"Discovering cross-table inclusion dependencies ({n_tables} tables)…")
            ind_by_table = _profile_inds(
                tables_info,
                max_error=self._ind_max_error,
                min_distinct=self._ind_min_distinct,
                threads=self._ind_threads,
                progress_cb=_progress,
            )
            _annotate_fks_with_inds(fk_by_table, ind_by_table)

        # Per-table analyses — accumulate into pack then write once
        for i, (table_id, info) in enumerate(sorted(tables_info.items()), 1):
            structural = info["structural"]
            table_data = info["table_data"]
            parquet_path = info["parquet"]
            n_cols = len(structural.get("columns", {}))
            n_rows = int(structural.get("row_count") or sampling.parquet_row_count(parquet_path))
            _progress(
                f"[{i}/{n_tables}] Table '{table_id}' "
                f"({n_rows:,} rows × {n_cols} cols) — "
                "functional dependencies, numeric & categorical associations…"
            )

            # Statistical passes (FD / numeric / categorical / OLS / Level 1) run
            # on a deterministic sample loaded straight from parquet, so very
            # large tables never materialise more than profile_max_rows rows.
            # FK/IND containment stays exact via the distinct-value getters above.
            stats_seed = GlobalSeed(self._seed).derive(f"relsample::{table_id}")
            stats_arrow, _ = sampling.load_sample(parquet_path, self._profile_max_rows, stats_seed)
            stats_n_rows = stats_arrow.num_rows

            fds = _profile_fds(stats_arrow, structural)
            num_assocs = _profile_numeric_assocs(stats_arrow, structural)
            cat_assocs = _profile_categorical_assocs(stats_arrow, structural)
            lin_combos = _profile_linear_combos(stats_arrow, structural, num_assocs, self._ols_seed)
            ordering_pairs = [
                {
                    "col_a": p["col_a"],
                    "col_b": p["col_b"],
                    "support_rate": p["support_rate"],
                    "direction": p["direction"],
                }
                for p in table_data.get("temporal_pair_evidence", [])
            ]

            relationships = {
                "functional_dependencies": fds,
                "candidate_foreign_keys": fk_by_table.get(table_id, []),
                "inclusion_dependencies": ind_by_table.get(table_id, []),
                "numeric_associations": num_assocs,
                "categorical_associations": cat_assocs,
                "linear_combinations": lin_combos,
                "ordering_pairs": ordering_pairs,
            }

            # Run Level 1 on the same sample as the statistical passes above, so
            # profile_max_rows caps every Desbordante algorithm uniformly.
            if self._level1_enabled:
                sampled_note = f", sampled to {stats_n_rows:,}" if stats_n_rows < n_rows else ""
                _progress(
                    f"[{i}/{n_tables}] Table '{table_id}' "
                    f"({stats_n_rows:,} rows{sampled_note}) — "
                    "Level 1 sweep (FD → AFD → PFD → DC → CFD)…"
                )

                def _l1_cb(msg: str, _tid: str = table_id) -> None:
                    _progress(f"  [{_tid}] {msg}")

                relationships = self._augment_with_level1(
                    run_dir,
                    stats_arrow,
                    structural,
                    table_id,
                    relationships,
                    ran_on="raw",
                    progress_cb=_l1_cb,
                )

            pack["tables"][table_id]["relationships"] = relationships

        _progress("Writing profiling pack…")
        self._finalize_pack_write(pack, pack_path)

    def _augment_with_level1(
        self,
        run_dir: Path,
        arrow_table: pa.Table,
        structural: dict[str, Any],
        table_id: str,
        relationships: dict[str, Any],
        *,
        ran_on: str = "raw",
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run Level 1 over one table and merge into its relationship sub-tree.

        Imported lazily: level1.fd reuses _compute_fd from this module, so a
        top-level import would be circular. Any Level 1 failure is caught here
        and recorded in ``level1_meta``, so it never blocks Stage 1.4.
        """
        try:
            from verity_builder.profiling.level1 import discover_level1_safe

            # Level 0 rule catalog usually does not exist yet at Stage 1.4
            # (rules are Stage 4); honoured only on a re-run after Stage 4.
            l0_catalog_path = run_dir / "04_rule_catalog_L0.json"
            rule_catalog_l0 = json.loads(l0_catalog_path.read_text()) if l0_catalog_path.exists() else None
            # discover_level1_safe runs Desbordante in a subprocess so that a
            # C++ segfault kills only the child process, not the web server.
            augmentation = discover_level1_safe(
                arrow_table,
                structural,
                table_id,
                seed=self._seed_int,
                version=PIPELINE_VERSION,
                config=self._level1_config,
                role_manifest_table=self._maybe_role_manifest(run_dir, table_id),
                existing_relationships=relationships,
                rule_catalog_l0=rule_catalog_l0,
                progress_cb=progress_cb,
            )
            if ran_on != "raw":
                augmentation.get("level1_meta", {})["ran_on"] = ran_on
            return _merge_augmentation(relationships, augmentation)
        except Exception as exc:  # pragma: no cover - defensive
            relationships["level1_meta"] = {
                "error": f"{type(exc).__name__}: {exc}",
                "families_run": [],
            }
            return relationships

    def _finalize_pack_write(self, pack: dict, pack_path: Path) -> None:
        """Record Level 1 provenance, clear a stale seal, and write the pack.

        Rewriting the relationship sub-tree invalidates any recorded seal, so the
        seal flag is cleared: leaving it set would make the next
        ``seal_run`` raise an ArtifactConflict on the changed hash. A
        ``profiling_pack_reseal_required`` flag is surfaced for the UI warning.
        """
        meta = pack.setdefault("pipeline_metadata", {})
        if self._level1_enabled and self._level1_config is not None:
            from verity_builder.profiling.level1.engine import desbordante_version

            meta["level1_config"] = self._level1_config.as_dict()
            meta["desbordante_version"] = desbordante_version()

        if self._ind_enabled:
            meta["ind_config"] = {
                "max_error": self._ind_max_error,
                "min_distinct": self._ind_min_distinct,
                "threads": self._ind_threads,
            }

        if meta.get("profiling_pack_sealed"):
            meta["profiling_pack_sealed"] = False
            meta.pop("profiling_pack_final_hash", None)
            meta["profiling_pack_reseal_required"] = True

        pack_path.write_text(json.dumps(pack, indent=2))

    def refine_with_mask(self, run_id: str) -> bool:
        """Deferred masking refinement (optional post-Stage-2 hook).

        If ``02_pre_existing_issues.json`` exists, rebuild each table's frame
        with L0-flagged cells (from the ``02_masks/<tid>.parquet`` boolean
        bitset) set to NULL, re-run Level 1 with ``ran_on="masked"``, re-merge,
        and clear the seal flag. Returns True if a refinement ran, else False.

        The first pass runs with ``ran_on="raw"`` because masking only exists
        after Stage 2; this pass repeats it on the masked table.
        """
        if not self._level1_enabled:
            return False
        run_dir = self._repo._root / run_id
        if not (run_dir / "02_pre_existing_issues.json").exists():
            return False
        pack_path = run_dir / "01_profiling_pack.json"
        pack = json.loads(pack_path.read_text())

        all_table_ids = sorted(pack.get("tables", {}).keys())
        n_tables = len(all_table_ids)
        _log.info("[relationship] Masked refinement: %d table(s)", n_tables)
        for i, (table_id, table_data) in enumerate(sorted(pack.get("tables", {}).items()), 1):
            _log.info(
                "[relationship] [%d/%d] Table '%s' — Level 1 sweep on masked data…",
                i,
                n_tables,
                table_id,
            )
            arrow_table = pq.read_table(run_dir / "00_tables" / f"{table_id}.parquet")
            df = arrow_table.to_pandas()
            mask_path = run_dir / "02_masks" / f"{table_id}.parquet"
            if mask_path.exists():
                mask_df = pq.read_table(mask_path).to_pandas()
                for col in df.columns:
                    if col in mask_df.columns:
                        df.loc[mask_df[col].astype(bool).to_numpy(), col] = None
            masked_arrow = pa.Table.from_pandas(df, preserve_index=False)
            relationships = self._augment_with_level1(
                run_dir,
                masked_arrow,
                table_data.get("structural", {}),
                table_id,
                table_data.get("relationships", {}),
                ran_on="masked",
            )
            pack["tables"][table_id]["relationships"] = relationships

        self._finalize_pack_write(pack, pack_path)
        return True
