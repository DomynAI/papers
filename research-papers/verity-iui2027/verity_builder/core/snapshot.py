# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Snapshot handling: SHA-256 content-addressing for uploaded files."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class Snapshot(BaseModel):
    """An uploaded file, identified by the SHA-256 of its bytes."""

    snapshot_id: str
    canonical_path: Path
    bytes: int
    detected_format: Literal["csv", "parquet", "ndjson", "xlsx", "zip"]

    model_config = {"arbitrary_types_allowed": True}


_FORMAT_MAP: dict[str, str] = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".ndjson": "ndjson",
    ".jsonl": "ndjson",
    ".xlsx": "xlsx",
    ".zip": "zip",
}


def _detect_format(path: Path) -> Literal["csv", "parquet", "ndjson", "xlsx", "zip"]:
    return _FORMAT_MAP.get(path.suffix.lower(), "csv")  # type: ignore[return-value]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def commit_snapshot(uploaded_path: Path, upload_dir: Path) -> Snapshot:
    """Copy uploaded_path into upload_dir keyed by SHA-256 and return a Snapshot."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    sha = _sha256_file(uploaded_path)
    fmt = _detect_format(uploaded_path)
    dest = upload_dir / f"{sha}{uploaded_path.suffix}"
    if not dest.exists():
        shutil.copy2(uploaded_path, dest)
    return Snapshot(
        snapshot_id=sha,
        canonical_path=dest,
        bytes=dest.stat().st_size,
        detected_format=fmt,
    )


def compute_run_id(snapshot_id: str, seed: int, version: str) -> str:
    """Deterministic run ID: sha256(snapshot_id|seed|version)[:16]."""
    payload = f"{snapshot_id}|{seed}|{version}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]
