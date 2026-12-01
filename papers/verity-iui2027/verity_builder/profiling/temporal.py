# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 1.3 — Temporal Contiguity-Aware Profiler.

Detects and characterises the temporal structure of date/datetime columns:
frequency (daily/weekly/monthly/hourly), gap pattern, weekday and holiday
alignment, and monotonicity.

Design choices:
- Frequency confidence = fraction of consecutive distinct-timestamp diffs
  within the tolerance band of the candidate period. Chi-squared GoF is
  approximated this way: under the null (data IS periodic at Δ) every diff
  falls in the tolerance band; deviation appears as reduced fraction.
  scipy.stats.chi2.sf is called with the tolerance-fraction-derived statistic.
- Monthly tolerance: ±2 days (calendar months vary 28-31).
- Gap threshold: diff > 1.5 x Δ.
- Ordering-candidate threshold: support_rate ≥ 0.85 to record, ≥ 0.98 to
  emit a rule (recorded here as evidence; rule synthesis decides the ≥ 0.98 cut).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.core.determinism import GlobalSeed
from verity_builder.profiling import sampling

if TYPE_CHECKING:
    import pandas as pd

_HOURLY_S = 3_600.0
_DAILY_S = 86_400.0
_WEEKLY_S = 7 * _DAILY_S
_MONTHLY_S = 30.4375 * _DAILY_S

# (expected_delta_seconds, tolerance_seconds)
_HYPOTHESES: dict[str, tuple[float, float]] = {
    "hourly": (_HOURLY_S, 0.5 * _HOURLY_S),
    "daily": (_DAILY_S, 0.5 * _DAILY_S),
    "weekly": (_WEEKLY_S, 0.5 * _WEEKLY_S),
    "monthly": (_MONTHLY_S, 2.0 * _DAILY_S),
}

_MIN_DIFFS_FOR_FREQ = 2  # need at least 2 diffs to infer frequency


def _to_epoch_s(series: pd.Series) -> np.ndarray:
    """Convert a datetime-like Series to float64 epoch seconds (UTC).

    Resolution-independent: pandas ≥ 2 backs datetimes with ns/us/ms/s units
    (pandas 3 defaults to ``datetime64[us]``), so we must not assume a fixed
    nanosecond scale. Subtracting the epoch and using ``total_seconds`` yields
    correct seconds regardless of the underlying unit.
    """
    import pandas as pd

    s = pd.Series(series)
    if not pd.api.types.is_datetime64_any_dtype(s):
        s = pd.to_datetime(s, errors="coerce")
    if hasattr(s.dtype, "tz") and s.dtype.tz is not None:  # pyright: ignore[reportAttributeAccessIssue]
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return (s - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()


def _freq_confidence_from_diffs(diffs_s: np.ndarray, delta_s: float, tol_s: float) -> float:
    """Fraction of diffs within [delta - tol, delta + tol]."""
    if len(diffs_s) == 0:
        return 0.0
    within = np.sum(np.abs(diffs_s - delta_s) <= tol_s)
    return float(within) / len(diffs_s)


def _chi_confidence(frac: float, n: int) -> float:
    """Convert fraction-within-tolerance to a chi²-inspired confidence.

    Models the situation as a chi-squared test: observed = (n_within, n_outside),
    expected = (n, 0). The chi² statistic = n_outside (each outlier contributes
    1 unit of squared deviation in the normalised form). Confidence = 1 - sf.
    Clipped to [0, 1].
    """
    try:
        from scipy.stats import chi2 as _chi2
    except ImportError:
        return frac

    n_outside = n - round(frac * n)
    if n_outside == 0:
        return 1.0
    # df = 1 (2-bin test with one free parameter)
    stat = float(n_outside)
    p = float(_chi2.sf(stat, df=1))
    return float(np.clip(1.0 - p, 0.0, 1.0))


def _infer_frequency(distinct_epoch_s: np.ndarray) -> tuple[str, float]:
    """Return (hypothesis, confidence) for a sorted array of epoch-second values."""
    if len(distinct_epoch_s) < _MIN_DIFFS_FOR_FREQ + 1:
        return "irregular", 0.0

    diffs = np.diff(distinct_epoch_s)
    diffs = diffs[diffs > 0]  # ignore zero diffs (duplicates after distinct)
    if len(diffs) < _MIN_DIFFS_FOR_FREQ:
        return "irregular", 0.0

    best_hyp = "irregular"
    best_conf = 0.0

    for hyp, (delta_s, tol_s) in _HYPOTHESES.items():
        frac = _freq_confidence_from_diffs(diffs, delta_s, tol_s)
        # Only valid if the dominant cluster IS at delta (not a harmonic).
        # Check that median diff is within 2x tolerance of expected delta.
        median_diff = float(np.median(diffs))
        if abs(median_diff - delta_s) > 2.0 * tol_s:
            continue
        conf = _chi_confidence(frac, len(diffs))
        if conf > best_conf:
            best_conf = conf
            best_hyp = hyp

    if best_conf < 0.5:
        return "irregular", best_conf
    return best_hyp, best_conf


def _gap_analysis(distinct_epoch_s: np.ndarray, hyp: str, conf: float) -> dict[str, Any]:
    if len(distinct_epoch_s) < 2:
        return {"gap_count": 0, "gap_lengths": {"mean": 0.0, "max": 0, "p95": 0, "tail_count": 0}}

    diffs = np.diff(distinct_epoch_s)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return {"gap_count": 0, "gap_lengths": {"mean": 0.0, "max": 0, "p95": 0, "tail_count": 0}}

    if hyp == "irregular":
        threshold = float(np.percentile(diffs, 95))
        gaps = diffs[diffs > threshold]
    else:
        delta_s = _HYPOTHESES[hyp][0]
        threshold = 1.5 * delta_s
        gaps = diffs[diffs > threshold]

    gap_count = len(gaps)
    if gap_count == 0:
        return {"gap_count": 0, "gap_lengths": {"mean": 0.0, "max": 0, "p95": 0, "tail_count": 0}}

    tail_threshold = 5.0 * (  # pyright: ignore[reportOperatorIssue]
        _HYPOTHESES.get(hyp, ("irregular", (diffs.max(), 0)))[0] if hyp != "irregular" else threshold
    )
    tail_count = int(np.sum(gaps > tail_threshold))

    return {
        "gap_count": gap_count,
        "gap_lengths": {
            "mean": float(gaps.mean()),
            "max": int(gaps.max()),
            "p95": int(np.percentile(gaps, 95)),
            "tail_count": tail_count,
        },
    }


def _weekday_distribution(epoch_s: np.ndarray) -> tuple[dict, bool, float]:
    """Return (weekday_dist, weekend_excluded, calendar_alignment_confidence).

    weekday_dist keys are str(0..6) where 0=Monday, 6=Sunday.
    """
    import pandas as pd

    if len(epoch_s) == 0:
        empty = {str(d): {"count": 0, "rate": 0.0} for d in range(7)}
        return empty, False, 0.0

    dts = pd.to_datetime(epoch_s, unit="s", utc=True)
    days = dts.day_of_week  # pyright: ignore[reportAttributeAccessIssue]  # 0=Mon ... 6=Sun
    n = len(days)

    counts = np.zeros(7, dtype=int)
    for d in days:
        counts[d] += 1

    rates = counts / n if n > 0 else np.zeros(7)
    dist = {str(d): {"count": int(counts[d]), "rate": float(rates[d])} for d in range(7)}

    weekend_excluded = bool((rates[5] + rates[6]) < 0.02)

    # Calendar alignment confidence
    try:
        from scipy.stats import chi2 as _chi2

        if weekend_excluded:
            # Test Mon-Fri uniformity
            mf_counts = counts[:5]
            n_mf = int(mf_counts.sum())
            if n_mf > 0 and mf_counts.sum() > 0:
                expected_mf = np.full(5, n_mf / 5.0)
                chi_stat = float(np.sum((mf_counts - expected_mf) ** 2 / expected_mf))
                p_mf = float(_chi2.sf(chi_stat, df=4))
                cal_conf = 1.0 if p_mf > 0.1 else float(np.clip(p_mf, 0.0, 1.0))
            else:
                cal_conf = 0.0
        else:
            # Test full-week uniformity
            n_all = int(counts.sum())
            if n_all > 0:
                expected_all = np.full(7, n_all / 7.0)
                chi_stat = float(np.sum((counts - expected_all) ** 2 / expected_all))
                p_all = float(_chi2.sf(chi_stat, df=6))
                cal_conf = float(np.clip(p_all, 0.0, 1.0))
            else:
                cal_conf = 0.0
    except ImportError:
        # Fallback: scaled fraction of non-weekend values
        cal_conf = float(1.0 - rates[5] - rates[6]) if weekend_excluded else 0.0

    return dist, weekend_excluded, float(cal_conf)


def _monotonicity(epoch_s_full: np.ndarray) -> str:
    """Check monotonicity on the full row-order series."""
    if len(epoch_s_full) < 2:
        return "non_decreasing"

    diffs = np.diff(epoch_s_full)
    if np.all(diffs >= 0):
        return "non_decreasing"
    if np.all(diffs <= 0):
        return "non_increasing"
    return "neither"


def _future_date_count(epoch_s_full: np.ndarray) -> int:
    """Count values strictly after today (UTC)."""
    import pandas as pd

    today_s = pd.Timestamp.now(tz="UTC").normalize().timestamp()
    return int(np.sum(epoch_s_full > today_s))


def _timezone_awareness(col: pa.ChunkedArray) -> str:
    """Classify timezone awareness from PyArrow column type."""
    t = col.type
    if pa.types.is_timestamp(t):
        return "utc" if t.tz else "naive"
    if pa.types.is_date(t):
        return "naive"
    # For object/mixed columns, inspect the tzinfo of every non-null value.
    try:
        series = col.to_pandas()
        has_tz = False
        has_naive = False
        for v in series.dropna():
            if hasattr(v, "tzinfo") and v.tzinfo is not None:
                has_tz = True
            else:
                has_naive = True
            if has_tz and has_naive:
                return "mixed"
        return "utc" if has_tz else "naive"
    except Exception:
        return "naive"


def _profile_temporal_column(
    col: pa.ChunkedArray,
    null_rate: float,
) -> dict[str, Any]:
    """Run all temporal analyses for one datetime column."""
    series = col.to_pandas()
    non_null_series = series.dropna()

    tz_aware = _timezone_awareness(col)

    if len(non_null_series) == 0:
        return {
            "frequency_hypothesis": "irregular",
            "frequency_confidence": 0.0,
            "gap_count": 0,
            "gap_lengths": {"mean": 0.0, "max": 0, "p95": 0, "tail_count": 0},
            "weekday_distribution": {str(d): {"count": 0, "rate": 0.0} for d in range(7)},
            "weekend_excluded": False,
            "calendar_alignment_confidence": 0.0,
            "monotonicity": "non_decreasing",
            "future_date_count": 0,
            "timezone_awareness": tz_aware,
        }

    # Epoch seconds for non-null values (full series, row order)
    epoch_full = _to_epoch_s(non_null_series)

    # Sorted distinct timestamps for frequency/gap analysis
    distinct_epoch = np.unique(epoch_full)

    hyp, conf = _infer_frequency(distinct_epoch)

    # Skip frequency/gap for single-row columns
    if len(non_null_series) <= 1:
        hyp, conf = "irregular", 0.0
        gap_data = {"gap_count": 0, "gap_lengths": {"mean": 0.0, "max": 0, "p95": 0, "tail_count": 0}}
    else:
        gap_data = _gap_analysis(distinct_epoch, hyp, conf)

    weekday_dist, weekend_excluded, cal_conf = _weekday_distribution(epoch_full)
    mono = _monotonicity(epoch_full)
    future_count = _future_date_count(epoch_full)

    result: dict[str, Any] = {
        "frequency_hypothesis": hyp,
        "frequency_confidence": round(conf, 6),
        "gap_count": gap_data["gap_count"],
        "gap_lengths": gap_data["gap_lengths"],
        "weekday_distribution": weekday_dist,
        "weekend_excluded": weekend_excluded,
        "calendar_alignment_confidence": round(cal_conf, 6),
        "monotonicity": mono,
        "future_date_count": future_count,
        "timezone_awareness": tz_aware,
    }
    return result


def _ordering_candidates(
    arrow_table: pa.Table,
    datetime_cols: list[str],
    null_rates: dict[str, float],
) -> list[dict[str, Any]]:
    """Emit ordering candidate pairs with support_rate ≥ 0.85."""
    import pandas as pd

    eligible = [c for c in datetime_cols if null_rates.get(c, 1.0) < 0.2]
    if len(eligible) < 2:
        return []

    df = arrow_table.select(eligible).to_pandas()
    candidates = []

    for i, col_a in enumerate(eligible):
        for col_b in eligible[i + 1 :]:
            mask = df[col_a].notna() & df[col_b].notna()
            n_valid = int(mask.sum())
            if n_valid == 0:
                continue

            a_vals = pd.to_datetime(df.loc[mask, col_a])
            b_vals = pd.to_datetime(df.loc[mask, col_b])

            support_a_le_b = float((a_vals <= b_vals).mean())

            try:
                gap_days = float((b_vals - a_vals).dt.total_seconds().median() / _DAILY_S)
            except Exception:
                gap_days = 0.0

            if support_a_le_b >= 0.85:
                candidates.append(
                    {
                        "col_a": col_a,
                        "col_b": col_b,
                        "support_rate": round(support_a_le_b, 6),
                        "median_gap_days": round(gap_days, 4),
                        "direction": "a_le_b",
                    }
                )
            elif (1.0 - support_a_le_b) >= 0.85:
                candidates.append(
                    {
                        "col_a": col_a,
                        "col_b": col_b,
                        "support_rate": round(1.0 - support_a_le_b, 6),
                        "median_gap_days": round(-gap_days, 4),
                        "direction": "b_le_a",
                    }
                )

    return candidates


def _merge_temporal_into_pack(
    run_dir: Path,
    table_id: str,
    temporal_columns: dict[str, dict[str, Any]],
    ordering_candidates: list[dict[str, Any]],
) -> None:
    pack_path = run_dir / "01_profiling_pack.json"
    pack = json.loads(pack_path.read_text())

    cols = pack["tables"][table_id]["structural"]["columns"]
    for col_name, temporal_data in temporal_columns.items():
        if col_name in cols:
            cols[col_name]["temporal"] = temporal_data

    pack["tables"][table_id]["temporal_pair_evidence"] = ordering_candidates
    pack_path.write_text(json.dumps(pack, indent=2))


class TemporalProfiler:
    """Profile temporal structure of datetime columns in a run.

    Parameters
    ----------
    repo:
        ArtifactRepository whose ``_root`` points to the runs directory.
    seed:
        Global pipeline seed (int). Passed as ``GlobalSeed(seed)`` internally.
    """

    def __init__(self, repo: ArtifactRepository, seed: int = 42) -> None:
        """Create the profiler.

        Args:
            repo: Artefact registry of the runs.
            seed: Run seed.
        """
        self._repo = repo
        self._seed = GlobalSeed(seed)

    def profile_run(self, run_id: str) -> None:
        """Profile every table and merge temporal data into 01_profiling_pack.json."""
        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(
                f"Profiling pack not found at {pack_path}. Run the structural profiler (Step 04) first."
            )

        pack = json.loads(pack_path.read_text())

        for table_id, table_data in pack.get("tables", {}).items():
            structural = table_data.get("structural", {})
            columns = structural.get("columns", {})

            # Read every row but only the datetime columns: cadence, gaps,
            # monotonicity and ordering need the complete ordered sequence, which
            # row sampling would destroy.
            datetime_cols = [c for c in sorted(columns) if columns[c].get("physical_dtype") == "datetime"]

            temporal_columns: dict[str, dict[str, Any]] = {}
            null_rates: dict[str, float] = {}

            if not datetime_cols:
                _merge_temporal_into_pack(run_dir, table_id, temporal_columns, [])
                continue

            parquet_path = run_dir / "00_tables" / f"{table_id}.parquet"
            arrow_table = sampling.load_columns(parquet_path, datetime_cols)

            for col_name in datetime_cols:
                null_rates[col_name] = float(columns[col_name].get("null_rate", 0.0))
                temporal_columns[col_name] = _profile_temporal_column(
                    col=arrow_table.column(col_name),
                    null_rate=null_rates[col_name],
                )

            ordering = _ordering_candidates(arrow_table, datetime_cols, null_rates)
            _merge_temporal_into_pack(run_dir, table_id, temporal_columns, ordering)
