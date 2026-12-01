# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 0 ingest: Pydantic models and main entry point."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.ingest.checks import (
    check_max_size_mode,
    check_min_size,
    count_duplicate_rows,
)
from verity_builder.ingest.dialect import CsvDialect, sniff_csv
from verity_builder.ingest.encoding import detect_and_normalise
from verity_builder.ingest.multitable import expand_xlsx, expand_zip
from verity_builder.ingest.normalise import normalise_columns


class CsvDialectModel(BaseModel):
    """CSV dialect as recorded in the ingest report."""

    delimiter: str
    quotechar: str
    has_header: bool
    line_terminator: str


class TableInfo(BaseModel):
    """One ingested table: identity, shape, column names and parse warnings."""

    table_id: str
    table_name: str
    row_count: int
    column_count: int
    column_names: list[str]
    column_name_collisions: list[str] = []
    parse_warnings: list[str] = []
    parquet_sha256: str = ""


class GateResults(BaseModel):
    """Results of the size gates that decide whether and how a table is profiled."""

    minimum_size_passed: bool
    maximum_size_mode: Literal["in_memory", "duckdb", "spark"] = "in_memory"


class IngestReport(BaseModel):
    """Stage 0 output: what was uploaded, how it was parsed and the tables it produced."""

    schema_version: str = "ingest_report/1.0"
    snapshot_id: str
    original_filename: str
    detected_format: Literal["csv", "parquet", "ndjson", "xlsx", "zip"]
    encoding_detected: str
    encoding_normalised_to: str = "utf-8"
    csv_dialect: CsvDialectModel | None = None
    tables: list[TableInfo]
    duplicate_row_rate_per_table: dict[str, float]
    gate_results: GateResults
    bytes_in: int
    ingested_at: str
    pipeline_version: str
    library_versions: dict[str, str]


_EXT_MAP: dict[str, Literal["csv", "parquet", "ndjson", "xlsx", "zip"]] = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".ndjson": "ndjson",
    ".jsonl": "ndjson",
    ".xlsx": "xlsx",
    ".zip": "zip",
}

_MAGIC: list[tuple[bytes, Literal["parquet", "zip"]]] = [
    (b"PAR1", "parquet"),
    (b"PK\x03\x04", "zip"),
]


def _detect_format(filename: str, raw: bytes) -> Literal["csv", "parquet", "ndjson", "xlsx", "zip"]:
    ext = Path(filename).suffix.lower()
    if ext in _EXT_MAP:
        return _EXT_MAP[ext]
    head = raw[:4]
    for magic, fmt in _MAGIC:
        if head.startswith(magic):
            return fmt
    return "csv"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stringify_cell(v: object) -> object:
    """Map a scalar cell to ``str`` while preserving nulls."""
    if v is None or (isinstance(v, float) and v != v):  # None or NaN
        return None
    return str(v)


def _coerce_mixed_object_columns(df: pd.DataFrame) -> list[str]:
    """Stringify object columns holding more than one Python type, in place.

    Excel sheets frequently yield such columns (e.g. a header-less
    ``Unnamed: N`` column mixing ints and text), which PyArrow cannot serialise
    ("Expected bytes, got a 'int' object"). Coercing them to a uniform string
    representation makes the canonical Parquet writable. Returns the coerced
    column names so the caller can record a parse warning.
    """
    coerced: list[str] = []
    for col in df.columns:
        if df[col].dtype != object:
            continue
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        if len({type(v) for v in non_null}) > 1:
            df[col] = df[col].map(_stringify_cell)
            coerced.append(str(col))
    return coerced


def _write_parquet(df: pd.DataFrame, path: Path) -> str:
    """Write canonical Parquet with deterministic settings. Returns file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        # Safety net: a residual object column still failed conversion — fall
        # back to stringifying every object column, then retry.
        safe = df.copy()
        for col in safe.columns:
            if safe[col].dtype == object:
                safe[col] = safe[col].map(_stringify_cell)
        table = pa.Table.from_pandas(safe, preserve_index=False)
    # Reorder columns alphabetically for deterministic Parquet output
    table = table.select(sorted(table.schema.names))
    pq.write_table(
        table,
        path,
        compression="zstd",
        use_dictionary=True,
        write_statistics=False,
    )
    return _sha256(path.read_bytes())


def _library_versions() -> dict[str, str]:
    import chardet

    return {
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "chardet": chardet.__version__,
    }


def _parse_csv(
    utf8_bytes: bytes,
    dialect: CsvDialect,
    parse_warnings: list[str],
) -> pd.DataFrame:
    """Parse CSV bytes using sniffed dialect; retries with python engine on failure."""
    common_kwargs: dict = dict(
        sep=dialect.delimiter,
        quotechar=dialect.quotechar,
        header=0 if dialect.has_header else None,
        low_memory=False,
        on_bad_lines="warn",
    )
    try:
        return pd.read_csv(io.BytesIO(utf8_bytes), **common_kwargs)
    except Exception as exc:
        parse_warnings.append(f"CSV c-engine parse error ({exc}); retrying with python engine")
    try:
        return pd.read_csv(io.BytesIO(utf8_bytes), engine="python", **common_kwargs)
    except Exception as exc2:
        raise ValueError(f"CSV parse failed on both engines: {exc2}") from exc2


def _stable_table_id(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()[:8]


def run_ingest(
    raw_bytes: bytes,
    original_filename: str,
    upload_dir: Path,
    runs_root: Path,
    run_id: str,
) -> tuple[IngestReport, dict[str, pd.DataFrame]]:
    """Stage 0 ingest.

    Writes:
      - uploads/{snapshot_id}{ext}            raw snapshot
      - runs/{run_id}/00_tables/{tid}.parquet  canonical Parquet per table
      - runs/{run_id}/00_ingest_report.json    IngestReport

    Returns (report, {table_id: DataFrame}).
    Second call with the same run_id returns cached report without re-processing.
    """
    report_path = runs_root / run_id / "00_ingest_report.json"
    tables_dir = runs_root / run_id / "00_tables"

    if report_path.exists():
        cached = IngestReport.model_validate_json(report_path.read_text())
        dfs: dict[str, pd.DataFrame] = {}
        for ti in cached.tables:
            p = tables_dir / f"{ti.table_id}.parquet"
            if p.exists():
                dfs[ti.table_id] = pd.read_parquet(p)
        return cached, dfs

    snapshot_id = _sha256(raw_bytes)
    upload_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(original_filename).suffix
    snap_path = upload_dir / f"{snapshot_id}{ext}"
    if not snap_path.exists():
        snap_path.write_bytes(raw_bytes)

    detected_format = _detect_format(original_filename, raw_bytes)

    # Detect the encoding of the raw bytes for every format, for library_versions parity.
    enc = detect_and_normalise(raw_bytes)
    encoding_detected = enc.detected
    utf8_bytes = enc.utf8_bytes

    csv_dialect_model: CsvDialectModel | None = None
    global_dialect_warnings: list[str] = []
    if detected_format == "csv":
        dialect, global_dialect_warnings = sniff_csv(raw_bytes)
        csv_dialect_model = CsvDialectModel(
            delimiter=dialect.delimiter,
            quotechar=dialect.quotechar,
            has_header=dialect.has_header,
            line_terminator=dialect.line_terminator,
        )

    RawEntry = tuple[str, str, pd.DataFrame, list[str]]
    raw_tables: list[RawEntry] = []  # pyright: ignore[reportInvalidTypeForm]

    if detected_format == "csv":
        assert csv_dialect_model is not None
        pw: list[str] = list(global_dialect_warnings)
        dialect_obj = CsvDialect(
            delimiter=csv_dialect_model.delimiter,
            quotechar=csv_dialect_model.quotechar,
            has_header=csv_dialect_model.has_header,
            line_terminator=csv_dialect_model.line_terminator,
        )
        df = _parse_csv(utf8_bytes, dialect_obj, pw)
        raw_tables.append((_stable_table_id(Path(original_filename).stem), Path(original_filename).stem, df, pw))

    elif detected_format == "parquet":
        df = pd.read_parquet(io.BytesIO(raw_bytes))
        raw_tables.append((_stable_table_id(Path(original_filename).stem), Path(original_filename).stem, df, []))

    elif detected_format == "ndjson":
        df = pd.read_json(io.BytesIO(utf8_bytes), lines=True)
        raw_tables.append((_stable_table_id(Path(original_filename).stem), Path(original_filename).stem, df, []))

    elif detected_format == "xlsx":
        from verity_builder.ingest.xlsx_parser import parse_xlsx_sheet

        sheets, sheet_warnings = expand_xlsx(raw_bytes)
        for sheet in sheets:
            sub_tables = parse_xlsx_sheet(raw_bytes, sheet.sheet_name)
            for sub_name, sub_df, sub_warnings in sub_tables:
                sub_id = _stable_table_id(sub_name)
                raw_tables.append((sub_id, sub_name, sub_df, list(sheet_warnings) + sub_warnings))

    elif detected_format == "zip":
        members, zip_warnings = expand_zip(raw_bytes)
        for member in members:
            mw: list[str] = list(zip_warnings)
            if member.suffix == ".csv":
                m_enc = detect_and_normalise(member.raw_bytes)
                m_dialect, m_dw = sniff_csv(member.raw_bytes)
                mw.extend(m_dw)
                m_df = _parse_csv(m_enc.utf8_bytes, m_dialect, mw)
            else:
                m_df = pd.read_parquet(io.BytesIO(member.raw_bytes))
            raw_tables.append((member.table_id, member.table_name, m_df, mw))

    table_infos: list[TableInfo] = []
    dup_rates: dict[str, float] = {}
    result_dfs: dict[str, pd.DataFrame] = {}
    all_min_size_passed = True
    all_max_size_mode: Literal["in_memory", "duckdb", "spark"] = "in_memory"

    for table_id, table_name, df, parse_warnings in raw_tables:
        norm = normalise_columns([str(c) for c in df.columns])
        df = df.copy()
        df.columns = pd.Index(norm.column_names)  # type: ignore[assignment]

        parse_warnings = list(parse_warnings)
        coerced = _coerce_mixed_object_columns(df)
        if coerced:
            parse_warnings.append("Coerced mixed-type column(s) to text for storage: " + ", ".join(coerced))

        min_ok = check_min_size(len(df), len(df.columns))
        max_mode = check_max_size_mode(len(df))
        dup_rate = count_duplicate_rows(df)

        if not min_ok:
            all_min_size_passed = False
        if max_mode != "in_memory":
            all_max_size_mode = max_mode

        parquet_sha = ""
        if min_ok:
            pq_path = tables_dir / f"{table_id}.parquet"
            parquet_sha = _write_parquet(df, pq_path)

        table_infos.append(
            TableInfo(
                table_id=table_id,
                table_name=table_name,
                row_count=len(df),
                column_count=len(df.columns),
                column_names=norm.column_names,
                column_name_collisions=norm.collisions,
                parse_warnings=parse_warnings,
                parquet_sha256=parquet_sha,
            )
        )
        dup_rates[table_id] = dup_rate
        result_dfs[table_id] = df

    report = IngestReport(
        snapshot_id=snapshot_id,
        original_filename=original_filename,
        detected_format=detected_format,
        encoding_detected=encoding_detected,
        encoding_normalised_to="utf-8",
        csv_dialect=csv_dialect_model,
        tables=table_infos,
        duplicate_row_rate_per_table=dup_rates,
        gate_results=GateResults(
            minimum_size_passed=all_min_size_passed,
            maximum_size_mode=all_max_size_mode,
        ),
        bytes_in=len(raw_bytes),
        ingested_at=datetime.now(UTC).isoformat(),
        pipeline_version=PIPELINE_VERSION,
        library_versions=_library_versions(),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2))

    return report, result_dfs
