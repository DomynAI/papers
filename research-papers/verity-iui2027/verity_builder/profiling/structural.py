# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 1.1 — Structural profiler.

Produces the structural slice of 01_profiling_pack.json: per-column physical
dtype, null counts, distinct counts, candidate-PK detection, and declared/
inferred FK surface. This is the cheapest pass and the epistemic foundation
for every later profiling module.
"""

from __future__ import annotations

import itertools
import json
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.core.determinism import GlobalSeed
from verity_builder.core.versioning import PIPELINE_VERSION

if TYPE_CHECKING:
    from collections.abc import Callable

    import duckdb

try:
    from datasketch import HyperLogLog as _HyperLogLog

    _HAS_DATASKETCH = True
except ImportError:  # pragma: no cover
    _HAS_DATASKETCH = False

_SCHEMA_VERSION = "profiling_pack/1.0"
_STRUCTURAL_SCHEMA_VERSION = "structural/1.0"
_HLL_THRESHOLD = 10_000_000
_MAX_PAIR_BUDGET = 5_000


class ProfileMode(str, Enum):
    """Profile in memory with pandas, or out of memory with DuckDB."""

    IN_MEMORY = "in_memory"
    OOM = "duckdb"


class FKTarget(BaseModel):
    """A column another table's column may reference."""

    table_id: str
    column: str


class ColumnStructuralProfile(BaseModel):
    """Structural profile of one column: type, nulls, distinct values and key status."""

    physical_dtype: Literal["string", "int64", "int32", "float64", "float32", "bool", "datetime", "mixed"]
    null_count: int
    null_rate: float
    blank_string_count: int
    row_count: int
    distinct_count: int
    distinct_count_method: Literal["exact", "hll"]
    cardinality_class: Literal["low", "medium", "high"]
    declared_pk: bool
    is_candidate_pk: bool
    declared_fk_target: FKTarget | None = None
    inferred_semantic_type: None = None
    inferable_numeric: bool = False
    precision_hint: str | None = None


class CandidateKeys(BaseModel):
    """Single columns and column pairs that uniquely identify a row."""

    single: list[str]
    composite_pairs: list[list[str]]


class TableStructuralProfile(BaseModel):
    """Structural profile of one table."""

    row_count: int
    column_count: int
    columns: dict[str, ColumnStructuralProfile]
    candidate_keys: CandidateKeys


StructuralProfile = TableStructuralProfile


def _map_arrow_type(t: pa.DataType) -> tuple[str, str | None]:
    """Map PyArrow DataType to (canonical_dtype, precision_hint)."""
    if pa.types.is_dictionary(t):
        return _map_arrow_type(t.value_type)
    if pa.types.is_null(t):
        return "string", None  # all-null column treated as string
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return "string", None
    if pa.types.is_int64(t) or pa.types.is_uint32(t) or pa.types.is_uint64(t):
        return "int64", None
    if (
        pa.types.is_int8(t)
        or pa.types.is_int16(t)
        or pa.types.is_int32(t)
        or pa.types.is_uint8(t)
        or pa.types.is_uint16(t)
    ):
        return "int32", None
    if pa.types.is_float32(t):
        return "float32", None
    if pa.types.is_float64(t):
        return "float64", None
    if pa.types.is_decimal(t):
        return "float64", f"decimal128({t.precision},{t.scale})"
    if pa.types.is_boolean(t):
        return "bool", None
    if pa.types.is_timestamp(t):
        tz_suffix = f"[tz={t.tz}]" if t.tz else ""
        return "datetime", f"timestamp[{t.unit}]{tz_suffix}"
    if pa.types.is_date(t) or pa.types.is_time(t):
        return "datetime", None
    return "mixed", None


def _cardinality_class(distinct: int) -> Literal["low", "medium", "high"]:
    if distinct <= 10:
        return "low"
    if distinct <= 1000:
        return "medium"
    return "high"


def _check_inferable_numeric(col: pa.ChunkedArray, null_count: int, row_count: int) -> bool:
    """Return True if ≥95% of non-null string values parse as numeric."""
    non_null_count = row_count - null_count
    if non_null_count == 0:
        return False
    non_null = col.filter(pc.invert(pc.is_null(col)))  # pyright: ignore[reportAttributeAccessIssue]
    series = non_null.to_pandas()
    parseable = pd.to_numeric(series, errors="coerce").notna().sum()  # pyright: ignore[reportAttributeAccessIssue]
    return float(parseable) / non_null_count >= 0.95


def _inferable_numeric_oom(con: duckdb.DuckDBPyConnection, safe_col: str, null_count: int, row_count: int) -> bool:
    """OOM counterpart of :func:`_check_inferable_numeric` (≥95% non-null parse).

    Uses DuckDB ``TRY_CAST(... AS DOUBLE)`` so no string column is pulled into
    memory; threshold and semantics match the in-memory check.
    """
    non_null_count = row_count - null_count
    if non_null_count == 0:
        return False
    parseable = con.execute(  # pyright: ignore[reportOptionalSubscript]
        f"SELECT COUNT(*) FROM _t WHERE {safe_col} IS NOT NULL AND TRY_CAST({safe_col} AS DOUBLE) IS NOT NULL"
    ).fetchone()[0]
    return float(parseable) / non_null_count >= 0.95


def _hll_hashfunc(seed: int) -> Callable[[bytes], int]:
    """Return a seeded hash function for HyperLogLog (bytes → uint32)."""
    import hashlib
    import hmac
    import struct

    key = seed.to_bytes(8, "big")

    def _h(data: bytes) -> int:
        return struct.unpack(">I", hmac.new(key, data, hashlib.sha256).digest()[:4])[0]

    return _h


def _distinct_count_hll(col: pa.ChunkedArray, seed: int) -> int:
    """HyperLogLog estimate of distinct non-null count."""
    non_null = col.filter(pc.invert(pc.is_null(col)))  # pyright: ignore[reportAttributeAccessIssue]
    n = len(non_null)
    if n == 0:
        return 0

    if _HAS_DATASKETCH:
        hll = _HyperLogLog(p=14, hashfunc=_hll_hashfunc(seed))  # pyright: ignore[reportPossiblyUnboundVariable]
        series = non_null.to_pandas()
        for v in series:
            hll.update(str(v).encode("utf-8", errors="replace"))
        return int(hll.count())

    # Fallback: sampling-based estimation when datasketch is unavailable.
    step = max(1, n // 100_000)
    indices = pa.array(range(0, n, step), type=pa.int64())
    sample = non_null.take(indices)
    sample_distinct = pc.count_distinct(sample).as_py()  # pyright: ignore[reportAttributeAccessIssue]
    return int(sample_distinct * (n / len(indices)))


def _load_declared_metadata(
    schema: pa.Schema,
) -> tuple[set[str], dict[str, FKTarget]]:
    """Parse primary_key and foreign_keys from Parquet schema metadata bytes."""
    meta = schema.metadata or {}
    declared_pks: set[str] = set()
    declared_fks: dict[str, FKTarget] = {}

    pk_raw = (meta.get(b"primary_key") or b"").decode("utf-8", errors="replace").strip()
    if pk_raw:
        declared_pks = {c.strip() for c in pk_raw.split(",") if c.strip()}

    fk_raw = (meta.get(b"foreign_keys") or b"").decode("utf-8", errors="replace").strip()
    if fk_raw:
        try:
            for fk in json.loads(fk_raw):
                declared_fks[fk["column"]] = FKTarget(
                    table_id=fk["table_id"],
                    column=fk["ref_column"],
                )
        except Exception:
            pass

    return declared_pks, declared_fks


def _composite_candidates(
    col_profiles: dict[str, ColumnStructuralProfile],
) -> list[str]:
    """Columns eligible to form a composite-PK pair, with the wide-table prune.

    Shared by the in-memory and OOM composite-key searches so both apply the
    identical candidate-selection and pruning policy.
    """
    # Only consider columns with no nulls that are not already single-column PKs.
    candidates = sorted(n for n, p in col_profiles.items() if not p.is_candidate_pk and p.null_count == 0)

    n_pairs = len(candidates) * (len(candidates) - 1) // 2
    if n_pairs > _MAX_PAIR_BUDGET:
        # Prune to medium/high cardinality columns for wide tables.
        candidates = [n for n in candidates if col_profiles[n].cardinality_class in ("medium", "high")]
    return candidates


def _find_composite_keys(
    table: pa.Table,
    col_profiles: dict[str, ColumnStructuralProfile],
    row_count: int,
) -> list[list[str]]:
    """Return alphabetically sorted list of [col_a, col_b] composite candidate PKs."""
    candidates = _composite_candidates(col_profiles)
    if len(candidates) < 2:
        return []

    df = table.select(candidates).to_pandas()
    composite: list[list[str]] = []

    for col_a, col_b in itertools.combinations(candidates, 2):
        n_unique = len(df.groupby([col_a, col_b], dropna=False))
        if n_unique == row_count:
            composite.append(sorted([col_a, col_b]))

    composite.sort()
    return composite


def _find_composite_keys_oom(
    con: duckdb.DuckDBPyConnection,
    col_profiles: dict[str, ColumnStructuralProfile],
    row_count: int,
) -> list[list[str]]:
    """DuckDB-backed composite-key search that streams from the ``_t`` view.

    Mirrors :func:`_find_composite_keys` but counts distinct pairs with a
    GROUP BY against the Parquet-backed view instead of materialising the table
    in pandas. Candidate columns are null-free (guaranteed by
    :func:`_composite_candidates`), so DISTINCT-pair semantics match the
    in-memory ``groupby(dropna=False)`` exactly.
    """
    candidates = _composite_candidates(col_profiles)
    if len(candidates) < 2:
        return []

    composite: list[list[str]] = []
    for col_a, col_b in itertools.combinations(candidates, 2):
        a, b = f'"{col_a}"', f'"{col_b}"'
        n_unique = con.execute(f"SELECT COUNT(*) FROM (SELECT {a}, {b} FROM _t GROUP BY {a}, {b})").fetchone()[0]  # pyright: ignore[reportOptionalSubscript]
        if n_unique == row_count:
            composite.append(sorted([col_a, col_b]))

    composite.sort()
    return composite


def _merge_into_pack(run_dir: Path, table_id: str, structural_data: dict) -> None:
    """Create or update 01_profiling_pack.json with the structural sub-tree."""
    pack_path = run_dir / "01_profiling_pack.json"
    if pack_path.exists():
        pack = json.loads(pack_path.read_text())
    else:
        pack = {
            "schema_version": _SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "tables": {},
        }

    if table_id not in pack["tables"]:
        pack["tables"][table_id] = {}
    pack["tables"][table_id]["structural"] = structural_data

    pack_path.write_text(json.dumps(pack, indent=2))


class StructuralProfiler:
    """Profile the structural characteristics of every table in a run.

    Parameters
    ----------
    repo:
        ArtifactRepository whose ``_root`` points to the runs directory.
    mode:
        ``IN_MEMORY`` uses pandas/PyArrow; ``OOM`` delegates counts to DuckDB
        for tables that exceed memory limits.
    seed:
        Global pipeline seed. ``GlobalSeed(seed).derive("structural")`` is used
        to seed the HyperLogLog estimator so results are reproducible.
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
            mode: In-memory or DuckDB profiling, from the ingest size gate.
            seed: Run seed.
        """
        self._repo = repo
        self._mode = mode
        self._hll_seed = GlobalSeed(seed).derive("structural")

    def profile_table(self, run_id: str, table_id: str) -> TableStructuralProfile:
        """Return the structural profile for one table.

        In OOM mode the canonical Parquet is never loaded into memory: only its
        schema is read and every count streams from disk via DuckDB. In-memory
        mode loads the full Arrow table.
        """
        parquet_path = self._repo._root / run_id / "00_tables" / f"{table_id}.parquet"
        if self._mode == ProfileMode.OOM:
            return self._profile_oom(parquet_path)
        arrow_table = pq.read_table(parquet_path)
        return self._profile_in_memory(arrow_table)

    def profile_run(self, run_id: str) -> None:
        """Profile every table and merge structural data into 01_profiling_pack.json.

        Each table is profiled independently. Successful tables are written to
        the pack, and failures are raised together at the end, so a missing
        table surfaces as an error.
        """
        run_dir = self._repo._root / run_id
        ingest_path = run_dir / "00_ingest_report.json"
        if not ingest_path.exists():
            raise FileNotFoundError(f"Ingest report not found: {ingest_path}")

        report = json.loads(ingest_path.read_text())

        failures: list[str] = []
        for table_info in report["tables"]:
            table_id = table_info["table_id"]
            try:
                profile = self.profile_table(run_id, table_id)
                _merge_into_pack(run_dir, table_id, profile.model_dump())
            except Exception as exc:
                name = table_info.get("table_name", table_id)
                failures.append(f"{name} ({table_id}): {exc}")

        if failures:
            raise RuntimeError(f"Structural profiling failed for {len(failures)} table(s): " + "; ".join(failures))

    def _profile_in_memory(self, table: pa.Table) -> TableStructuralProfile:
        row_count = table.num_rows
        declared_pks, declared_fks = _load_declared_metadata(table.schema)
        col_profiles: dict[str, ColumnStructuralProfile] = {}

        for col_name in sorted(table.schema.names):  # alphabetical for determinism
            col = table.column(col_name)
            physical_dtype, precision_hint = _map_arrow_type(col.type)

            null_count: int = pc.sum(pc.is_null(col)).as_py() or 0  # pyright: ignore[reportAttributeAccessIssue]
            null_rate = null_count / row_count if row_count > 0 else 0.0

            blank_string_count = 0
            if physical_dtype == "string" and null_count < row_count:
                non_null = col.filter(pc.invert(pc.is_null(col)))  # pyright: ignore[reportAttributeAccessIssue]
                blank_string_count = pc.sum(pc.equal(non_null, "")).as_py() or 0  # pyright: ignore[reportAttributeAccessIssue]

            if pa.types.is_null(col.type):
                # pa.null() has no kernel for count_distinct; all values are null.
                distinct_count: int = 0
                method: Literal["exact", "hll"] = "exact"
            elif row_count <= _HLL_THRESHOLD:
                distinct_count = pc.count_distinct(col).as_py()  # pyright: ignore[reportAttributeAccessIssue]
                method = "exact"
            else:
                distinct_count = _distinct_count_hll(col, self._hll_seed)
                method = "hll"

            cardinality = _cardinality_class(distinct_count)
            is_candidate_pk = row_count > 0 and null_count == 0 and distinct_count == row_count

            inferable_numeric = False
            if physical_dtype == "string":
                inferable_numeric = _check_inferable_numeric(col, null_count, row_count)

            col_profiles[col_name] = ColumnStructuralProfile(
                physical_dtype=physical_dtype,  # type: ignore[arg-type]
                null_count=null_count,
                null_rate=null_rate,
                blank_string_count=blank_string_count,
                row_count=row_count,
                distinct_count=distinct_count,
                distinct_count_method=method,
                cardinality_class=cardinality,  # type: ignore[arg-type]
                declared_pk=col_name in declared_pks,
                is_candidate_pk=is_candidate_pk,
                declared_fk_target=declared_fks.get(col_name),
                inferable_numeric=inferable_numeric,
                precision_hint=precision_hint,
            )

        composite = _find_composite_keys(table, col_profiles, row_count)
        single_pks = sorted(n for n, p in col_profiles.items() if p.is_candidate_pk)

        return TableStructuralProfile(
            row_count=row_count,
            column_count=len(col_profiles),
            columns=col_profiles,
            candidate_keys=CandidateKeys(single=single_pks, composite_pairs=composite),
        )

    def _profile_oom(self, parquet_path: Path) -> TableStructuralProfile:
        """DuckDB-backed structural profile that streams the Parquet from disk.

        No row data is loaded into Python: only the Parquet schema is read, and
        every count (null, blank, distinct, composite-key) runs as SQL against a
        *view* over ``read_parquet`` so DuckDB scans row-groups instead of
        materialising the whole table. This is what lets very large tables (tens
        of millions of rows) profile without exhausting memory.
        """
        try:
            import duckdb
        except ImportError:
            return self._profile_in_memory(pq.read_table(parquet_path))

        schema = pq.read_schema(parquet_path)
        row_count = pq.read_metadata(parquet_path).num_rows
        declared_pks, declared_fks = _load_declared_metadata(schema)
        col_profiles: dict[str, ColumnStructuralProfile] = {}

        con = duckdb.connect(":memory:")
        try:
            # Silence the ANSI progress bar — profilers run headless and it
            # would otherwise flood the background-task logs.
            try:
                con.execute("SET enable_progress_bar=false")
            except Exception:
                pass
            escaped = str(parquet_path).replace("'", "''")
            # A VIEW (not a TABLE) keeps the data on disk: each query streams the
            # Parquet rather than copying every row into the in-memory database.
            con.execute(f"CREATE VIEW _t AS SELECT * FROM read_parquet('{escaped}')")

            for col_name in sorted(schema.names):
                field_type = schema.field(col_name).type
                physical_dtype, precision_hint = _map_arrow_type(field_type)
                safe_col = f'"{col_name}"'

                null_count: int = con.execute(f"SELECT COUNT(*) FROM _t WHERE {safe_col} IS NULL").fetchone()[0]  # pyright: ignore[reportOptionalSubscript]
                null_rate = null_count / row_count if row_count > 0 else 0.0

                blank_string_count = 0
                if physical_dtype == "string":
                    blank_string_count = con.execute(f"SELECT COUNT(*) FROM _t WHERE {safe_col} = ''").fetchone()[0]  # pyright: ignore[reportOptionalSubscript]

                if pa.types.is_null(field_type):
                    distinct_count: int = 0
                    method: Literal["exact", "hll"] = "exact"
                elif row_count <= _HLL_THRESHOLD:
                    distinct_count = con.execute(f"SELECT COUNT(DISTINCT {safe_col}) FROM _t").fetchone()[0]  # pyright: ignore[reportOptionalSubscript]
                    method = "exact"
                else:
                    # approx_count_distinct is a HyperLogLog estimate and ignores
                    # NULLs, matching the in-memory HLL path's contract.
                    distinct_count = con.execute(f"SELECT approx_count_distinct({safe_col}) FROM _t").fetchone()[0]  # pyright: ignore[reportOptionalSubscript]
                    method = "hll"

                cardinality = _cardinality_class(distinct_count)
                is_candidate_pk = row_count > 0 and null_count == 0 and distinct_count == row_count

                inferable_numeric = False
                if physical_dtype == "string":
                    inferable_numeric = _inferable_numeric_oom(con, safe_col, null_count, row_count)

                col_profiles[col_name] = ColumnStructuralProfile(
                    physical_dtype=physical_dtype,  # type: ignore[arg-type]
                    null_count=null_count,
                    null_rate=null_rate,
                    blank_string_count=blank_string_count,
                    row_count=row_count,
                    distinct_count=distinct_count,
                    distinct_count_method=method,
                    cardinality_class=cardinality,  # type: ignore[arg-type]
                    declared_pk=col_name in declared_pks,
                    is_candidate_pk=is_candidate_pk,
                    declared_fk_target=declared_fks.get(col_name),
                    inferable_numeric=inferable_numeric,
                    precision_hint=precision_hint,
                )

            composite = _find_composite_keys_oom(con, col_profiles, row_count)
        finally:
            con.close()

        single_pks = sorted(n for n, p in col_profiles.items() if p.is_candidate_pk)

        return TableStructuralProfile(
            row_count=row_count,
            column_count=len(col_profiles),
            columns=col_profiles,
            candidate_keys=CandidateKeys(single=single_pks, composite_pairs=composite),
        )
