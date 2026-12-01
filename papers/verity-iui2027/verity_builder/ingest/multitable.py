# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""ZIP/XLSX multi-table expansion."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class ZipMember:
    """One table file read from a zip archive."""

    table_id: str
    table_name: str
    raw_bytes: bytes
    suffix: str  # ".csv" or ".parquet"


@dataclass
class XlsxSheet:
    """One sheet of an Excel workbook, ingested as a table."""

    table_id: str
    sheet_name: str


def _stable_id(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()[:8]


def expand_zip(raw: bytes) -> tuple[list[ZipMember], list[str]]:
    """Expand ZIP; only top-level CSV/Parquet members are included."""
    members: list[ZipMember] = []
    warnings: list[str] = []

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.endswith("/"):
                continue
            bare = name.rstrip("/")
            if "/" in bare:
                warnings.append(f"Skipping nested ZIP entry: {name}")
                continue
            suffix = Path(name).suffix.lower()
            if suffix not in (".csv", ".parquet"):
                continue
            members.append(
                ZipMember(
                    table_id=_stable_id(name),
                    table_name=Path(name).stem,
                    raw_bytes=zf.read(name),
                    suffix=suffix,
                )
            )

    return members, warnings


def expand_xlsx(raw: bytes) -> tuple[list[XlsxSheet], list[str]]:
    """Return one XlsxSheet per sheet in the workbook."""
    xl = pd.ExcelFile(io.BytesIO(raw))
    sheets = [XlsxSheet(table_id=_stable_id(name), sheet_name=name) for name in xl.sheet_names]
    return sheets, []
