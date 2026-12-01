# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 1.2 — Distributional profiler.

Produces the distributional slice of 01_profiling_pack.json for every column:
numeric percentiles + outlier counts, categorical top-K + entropy, string-shape
stats, boolean rates, and date ranges.

Design choices (referenced in the paper appendix):
- Quantile interpolation: numpy 'linear' = Hyndman-Fan type 7. Pinned explicitly
  because the L0 rule synthesiser (rules/catalog.py) derives range bounds from these quantiles.
- IQR outlier fences: 3x and 5x (Tukey 1977). Counts only; per-cell flags are
  the data health check's job (Stage 2).
- Modality: BIC-selected GMM capped at 3 components. The cap avoids overfitting
  on large samples and keeps the label interpretable.
- Grubbs test: two-sided, single-pass, lower-bound p = 1e-300 (Grubbs 1969).
"""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.core.determinism import GlobalSeed
from verity_builder.profiling import sampling
from verity_builder.profiling.structural import ProfileMode

_SCHEMA_VERSION = "profiling_pack/1.0"
# Row cap for distributional sampling. Tables at or below it load in full;
# larger tables are deterministically sampled so percentiles/shape stay accurate
# while memory stays bounded. Tuned above the typical fact-dimension sizes seen
# in practice (~1-2M rows).
_DIST_MAX_ROWS = 2_000_000
_TOP_K = 50
_STRING_SAMPLE_SIZE = 5_000
_GMM_MAX_COMPONENTS = 3
_GMM_MIN_SAMPLES = 10  # fewer samples → GMM fit is unreliable

_BOOL_LIKE_STRINGS: frozenset[str] = frozenset({"true", "false", "yes", "no", "y", "n"})
_BOOL_LIKE_INTS: frozenset[int] = frozenset({0, 1})
_TRUE_STRINGS: frozenset[str] = frozenset({"true", "yes", "y", "1"})
_FALSE_STRINGS: frozenset[str] = frozenset({"false", "no", "n", "0"})


def _grubbs_p_value(finite: np.ndarray) -> float | None:
    """Two-sided Grubbs outlier test p-value.

    Returns None when n < 7 (test is undefined) or std == 0 (constant column).
    Lower bound is clamped to 1e-300. Reference: Grubbs (1969).

    The critical-value formula is inverted to derive the t-statistic:
        G_crit = ((n-1)/√n) · √(t² / (n-2+t²))
        ⟹ t² = G² · n · (n-2) / ((n-1)² - G² · n)
    Overall p = 2n · P(T_{n-2} ≥ t), because alpha/(2n) appears in the critical
    value (two-sided test over n candidates).
    """
    try:
        from scipy import stats as sp_stats
    except ImportError:
        return None

    n = len(finite)
    if n < 7:
        return None
    std = float(np.std(finite, ddof=1))
    if std == 0.0:
        return None

    G = float(np.max(np.abs(finite - np.mean(finite))) / std)

    denom = (n - 1) ** 2 - n * G**2
    if denom <= 0:
        return 1e-300  # extreme outlier; p-value approaches zero
    t_sq = G**2 * n * (n - 2) / denom
    if t_sq <= 0:
        return 1.0
    t = math.sqrt(t_sq)
    p = 2.0 * n * float(sp_stats.t.sf(t, df=n - 2))
    return max(1e-300, min(1.0, p))


def _modality_test(finite: np.ndarray, modality_seed: int) -> tuple[str, int]:
    """Fit 1-3 component Gaussian Mixture; select by BIC (lower = better).

    Capped at _GMM_MAX_COMPONENTS for interpretability. Returns ("unknown", 1)
    on fit failure or when fewer than _GMM_MIN_SAMPLES finite values are present.
    """
    try:
        from sklearn.mixture import GaussianMixture
    except ImportError:
        return "unknown", 1

    n = len(finite)
    if n < _GMM_MIN_SAMPLES:
        return "unknown", 1

    X = finite.reshape(-1, 1)
    best_bic = np.inf
    best_k = 1

    for k in range(1, _GMM_MAX_COMPONENTS + 1):
        if n < k:
            break
        try:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                random_state=modality_seed,
            )
            gmm.fit(X)
            bic = float(gmm.bic(X))
            if bic < best_bic:
                best_bic = bic
                best_k = k
        except Exception:
            continue

    label_map = {1: "unimodal", 2: "bimodal", 3: "multimodal"}
    return label_map.get(best_k, "multimodal"), best_k


def _numeric_stats(values: list[Any], modality_seed: int) -> dict[str, Any]:
    """Percentiles, rates, IQR outlier counts, Grubbs p-value, and modality."""
    n_total = len(values)
    if n_total == 0:
        return _empty_numeric()

    arr = np.array([float(v) if v is not None else np.nan for v in values], dtype=np.float64)

    nan_rate = float(np.sum(np.isnan(arr)) / n_total)
    infinity_rate = float(np.sum(np.isinf(arr)) / n_total)
    zero_rate = float(np.sum(arr == 0.0) / n_total)
    negative_rate = float(np.sum(arr < 0.0) / n_total)

    finite = arr[np.isfinite(arr)]
    n_finite = len(finite)

    if n_finite == 0:
        return {
            **_empty_numeric(),
            "zero_rate": zero_rate,
            "negative_rate": negative_rate,
            "infinity_rate": infinity_rate,
            "nan_rate": nan_rate,
        }

    # Percentiles — numpy 'linear' interpolation = Hyndman-Fan type 7.
    # 'method' replaces the deprecated 'interpolation' kwarg (numpy >= 1.22).
    try:
        q = np.nanpercentile(finite, [1, 5, 25, 50, 75, 95, 99], method="linear")
    except TypeError:  # numpy < 1.22 fallback
        q = np.nanpercentile(finite, [1, 5, 25, 50, 75, 95, 99], interpolation="linear")  # type: ignore[call-arg]
    p1, p5, p25, p50, p75, p95, p99 = [float(x) for x in q]
    iqr = p75 - p25

    # IQR outlier counts applied to all non-null values (including ±∞).
    non_null = arr[~np.isnan(arr)]
    iqr_outliers_3x = int(np.sum((non_null < p25 - 3.0 * iqr) | (non_null > p75 + 3.0 * iqr)))
    iqr_outliers_5x = int(np.sum((non_null < p25 - 5.0 * iqr) | (non_null > p75 + 5.0 * iqr)))

    std = float(np.std(finite, ddof=1)) if n_finite > 1 else 0.0

    # Grubbs test (finite values only; skipped when std == 0).
    grubbs_p = _grubbs_p_value(finite) if std != 0.0 else None

    # Modality (a constant column is unimodal by convention).
    if std == 0.0:
        modality_label, modality_k = "unimodal", 1
    else:
        modality_label, modality_k = _modality_test(finite, modality_seed)

    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "std": std,
        "p1": p1,
        "p5": p5,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
        "p99": p99,
        "zero_rate": zero_rate,
        "negative_rate": negative_rate,
        "infinity_rate": infinity_rate,
        "nan_rate": nan_rate,
        "iqr_outliers_3x": iqr_outliers_3x,
        "iqr_outliers_5x": iqr_outliers_5x,
        "grubbs_p_value": grubbs_p,
        "modality_test": modality_label,
        "modality_n_components": modality_k,
    }


def _empty_numeric() -> dict[str, Any]:
    return {
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
        "p1": None,
        "p5": None,
        "p25": None,
        "p50": None,
        "p75": None,
        "p95": None,
        "p99": None,
        "zero_rate": 0.0,
        "negative_rate": 0.0,
        "infinity_rate": 0.0,
        "nan_rate": 0.0,
        "iqr_outliers_3x": None,
        "iqr_outliers_5x": None,
        "grubbs_p_value": None,
        "modality_test": "unknown",
        "modality_n_components": 1,
    }


def _categorical_stats(values: list[Any], distinct_count: int, row_count: int) -> dict[str, Any]:
    """Top-K values, Shannon entropy (bits), coverage, and long-tail size.

    Top-K sorted by count descending; ties broken by lexicographic order of
    str(value). K = min(50, distinct_count).
    """
    freq: dict[Any, int] = {}
    for v in values:
        if v is not None:
            freq[v] = freq.get(v, 0) + 1

    n_non_null = sum(freq.values())

    sorted_items = sorted(freq.items(), key=lambda x: (-x[1], str(x[0])))

    K = min(_TOP_K, max(distinct_count, len(freq)))
    top_k_items = sorted_items[:K]
    top_k: list[dict[str, Any]] = [
        {"value": v, "count": c, "rate": c / row_count if row_count > 0 else 0.0} for v, c in top_k_items
    ]

    long_tail_size = sum(1 for c in freq.values() if c <= 2)
    coverage_top_k = sum(c for _, c in top_k_items) / row_count if row_count > 0 else 0.0

    # Shannon entropy over the full distribution (not just top-K).
    entropy_bits = 0.0
    if n_non_null > 0:
        for c in freq.values():
            p = c / n_non_null
            if p > 0.0:
                entropy_bits -= p * math.log2(p)

    return {
        "top_k": top_k,
        "long_tail_size": long_tail_size,
        "entropy_bits": entropy_bits,
        "coverage_top_k": coverage_top_k,
    }


def _string_shape_stats(values: list[Any], sample_seed: int) -> dict[str, Any]:
    """Length stats, charset classification, and control-character rate.

    Charset is determined by sampling up to _STRING_SAMPLE_SIZE non-null cells
    (seeded). Control-char rate is computed over all non-null values.
    """
    rng = np.random.default_rng(sample_seed)
    non_null = [str(v) for v in values if v is not None]
    n_non_null = len(non_null)

    if n_non_null == 0:
        return {
            "avg_length": None,
            "max_length": None,
            "min_length": None,
            "charset": "ascii",
            "control_char_rate": 0.0,
        }

    lengths = [len(s) for s in non_null]
    avg_length = float(np.mean(lengths))
    max_length = int(max(lengths))
    min_length = int(min(lengths))

    if n_non_null > _STRING_SAMPLE_SIZE:
        idx = rng.choice(n_non_null, size=_STRING_SAMPLE_SIZE, replace=False)
        sample = [non_null[i] for i in idx]
    else:
        sample = non_null

    has_ascii_only_cell = False
    has_non_ascii_cell = False
    for cell in sample:
        if all(ord(c) <= 0x7F for c in cell):
            has_ascii_only_cell = True
        else:
            has_non_ascii_cell = True
        if has_ascii_only_cell and has_non_ascii_cell:
            break

    if has_ascii_only_cell and has_non_ascii_cell:
        charset = "mixed"
    elif has_non_ascii_cell:
        charset = "unicode"
    else:
        charset = "ascii"

    control_count = sum(1 for s in non_null if any(unicodedata.category(c) == "Cc" for c in s))
    control_char_rate = control_count / n_non_null

    return {
        "avg_length": avg_length,
        "max_length": max_length,
        "min_length": min_length,
        "charset": charset,
        "control_char_rate": control_char_rate,
    }


def _is_bool_like(values: list[Any], physical_dtype: str, cardinality_class: str) -> bool:
    """Return True if distinct non-null values ⊂ a recognized boolean-like set."""
    if physical_dtype == "bool":
        return True
    if cardinality_class not in ("low", "medium"):
        return False
    non_null = [v for v in values if v is not None]
    if not non_null:
        return False
    if physical_dtype in ("int64", "int32"):
        return all(v in _BOOL_LIKE_INTS for v in non_null)
    if physical_dtype == "string":
        return all(str(v).strip().lower() in _BOOL_LIKE_STRINGS for v in non_null)
    return False


def _boolean_stats(values: list[Any], physical_dtype: str, row_count: int) -> dict[str, float]:
    """True/false/null rates for boolean or boolean-like columns."""
    null_count = sum(1 for v in values if v is None)
    true_count = 0
    false_count = 0

    for v in values:
        if v is None:
            continue
        if physical_dtype == "bool":
            if v:
                true_count += 1
            else:
                false_count += 1
        elif physical_dtype in ("int64", "int32"):
            if v == 1:
                true_count += 1
            elif v == 0:
                false_count += 1
        else:  # string
            s = str(v).strip().lower()
            if s in _TRUE_STRINGS:
                true_count += 1
            elif s in _FALSE_STRINGS:
                false_count += 1

    denom = row_count if row_count > 0 else 1
    return {
        "true_rate": true_count / denom,
        "false_rate": false_count / denom,
        "null_rate": null_count / denom,
    }


def _date_stats(values: list[Any]) -> dict[str, Any]:
    """Min/max dates and range in days for datetime columns."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return {"min_date": None, "max_date": None, "range_days": 0}

    min_val = min(non_null)
    max_val = max(non_null)

    min_str = min_val.isoformat() if hasattr(min_val, "isoformat") else str(min_val)
    max_str = max_val.isoformat() if hasattr(max_val, "isoformat") else str(max_val)

    try:
        range_days = int((max_val - min_val).days)
    except Exception:
        range_days = 0

    return {"min_date": min_str, "max_date": max_str, "range_days": range_days}


def _profile_column(
    col: pa.ChunkedArray,
    struct_col: dict[str, Any],
    modality_seed: int,
    col_seed: int,
) -> dict[str, Any]:
    """Dispatch distributional profiling for one column based on its structural profile.

    ``cardinality_class`` is a full-table property and always taken from the
    structural pass. The rate denominators (``row_count``) and ``distinct_count``
    are instead derived from the data actually passed in: for a fully-loaded
    column this equals the structural values, but when ``col`` is a memory-bounded
    sample of a very large table the rates stay self-consistent with the sample
    rather than mixing sample counts with the full-table row count.
    """
    physical_dtype: str = struct_col["physical_dtype"]
    cardinality_class: str = struct_col["cardinality_class"]
    distinct_count: int = struct_col["distinct_count"]
    row_count: int = struct_col["row_count"]

    values = col.to_pylist()

    # Sample detection: when fewer rows arrived than the structural row_count the
    # column was down-sampled upstream, so recompute the denominators on the
    # sample (distinct only when it feeds categorical rates — cheap on a sample).
    n = len(values)
    if n != row_count:
        row_count = n
        if not pa.types.is_null(col.type):
            distinct_count = pc.count_distinct(col).as_py()  # pyright: ignore[reportAttributeAccessIssue]
        else:
            distinct_count = 0

    result: dict[str, Any] = {}

    # Numeric block — float/int types only; mixed is excluded.
    if physical_dtype in ("float64", "float32", "int64", "int32"):
        result["numeric"] = _numeric_stats(values, modality_seed)

    # Categorical block — low/medium cardinality string, int, or bool.
    if cardinality_class in ("low", "medium") and physical_dtype in ("string", "int64", "int32", "bool"):
        result["categorical"] = _categorical_stats(values, distinct_count, row_count)

    # String-shape block — every string column and mixed-type columns.
    if physical_dtype in ("string", "mixed"):
        result["string_shape"] = _string_shape_stats(values, col_seed)

    # Boolean block — bool dtype and boolean-like categoricals.
    if _is_bool_like(values, physical_dtype, cardinality_class):
        result["boolean"] = _boolean_stats(values, physical_dtype, row_count)

    # Date block: native datetime columns only.
    if physical_dtype == "datetime":
        result["date"] = _date_stats(values)

    return result


def _merge_distributional_into_pack(run_dir: Path, table_id: str, dist_columns: dict[str, dict[str, Any]]) -> None:
    """Write distributional data into each column entry of 01_profiling_pack.json."""
    pack_path = run_dir / "01_profiling_pack.json"
    pack = json.loads(pack_path.read_text())

    cols = pack["tables"][table_id]["structural"]["columns"]
    for col_name, dist_data in dist_columns.items():
        if col_name in cols:
            cols[col_name]["distributional"] = dist_data

    pack_path.write_text(json.dumps(pack, indent=2))


class DistributionalProfiler:
    """Profile the distributional characteristics of every table in a run.

    Reads structural data from 01_profiling_pack.json (written by the structural profiler) and
    enriches each column entry with a ``distributional`` sub-tree.

    Parameters
    ----------
    repo:
        ArtifactRepository whose ``_root`` points to the runs directory.
    mode:
        Unused: ``IN_MEMORY`` and ``OOM`` both load one column at a time
        through ``sampling.load_sample``.
    seed:
        Global pipeline seed. Per-column sampling seeds are derived via
        ``GlobalSeed(seed).derive("distributional:<col>")``.
        GMM modality seed: ``GlobalSeed(seed).derive("modality")``.
    """

    def __init__(
        self,
        repo: ArtifactRepository,
        mode: ProfileMode = ProfileMode.IN_MEMORY,
        seed: int = 42,
    ) -> None:
        """Create the profiler.

        Args:
            repo: Artefact registry of the runs.
            mode: Profiling mode from the ingest size gate; unused.
            seed: Run seed.
        """
        self._repo = repo
        self._mode = mode
        self._seed = seed
        self._modality_seed = GlobalSeed(seed).derive("modality")

    def profile_run(self, run_id: str) -> None:
        """Profile every table and merge distributional data into 01_profiling_pack.json.

        Raises FileNotFoundError if the pack does not exist (structural profiler
        must run first).
        """
        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(
                f"Profiling pack not found at {pack_path}. Run the structural profiler (Step 04) first."
            )

        pack = json.loads(pack_path.read_text())

        for table_id, table_data in pack.get("tables", {}).items():
            structural = table_data.get("structural", {})

            parquet_path = run_dir / "00_tables" / f"{table_id}.parquet"
            schema_names = pq.read_schema(parquet_path).names

            dist_columns: dict[str, dict[str, Any]] = {}

            # Alphabetical iteration for determinism. Each column is loaded on
            # its own — and reservoir-sampled when the table is very large — so
            # peak memory is one (capped) column at a time, never the full table.
            for col_name in sorted(schema_names):
                struct_col = structural.get("columns", {}).get(col_name)
                if struct_col is None:
                    continue

                col_seed = GlobalSeed(self._seed).derive(f"distributional:{col_name}")
                sample, _sampled = sampling.load_sample(parquet_path, _DIST_MAX_ROWS, col_seed, columns=[col_name])
                col = sample.column(col_name)

                dist_columns[col_name] = _profile_column(
                    col=col,
                    struct_col=struct_col,
                    modality_seed=self._modality_seed,
                    col_seed=col_seed,
                )

            _merge_distributional_into_pack(run_dir, table_id, dist_columns)
