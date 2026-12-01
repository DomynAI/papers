# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Workspace runs: discovery, identity, and ingest of a new snapshot."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from verity_builder.core.snapshot import compute_run_id
from verity_builder.core.versioning import PIPELINE_VERSION
from verity_web import config
from verity_web.repo import read_json


@dataclass
class RunSummary:
    """One row of the run list."""

    run_id: str
    table_name: str
    table_id: str
    rows: int
    cols: int
    pipeline_version: str
    n_candidates: int
    sealed: bool
    ingested_at: str

    @property
    def short(self) -> str:
        """The first eight characters of the run id."""
        return self.run_id[:8]

    @property
    def stale(self) -> bool:
        """Whether the run was built by another pipeline version."""
        return bool(self.pipeline_version) and self.pipeline_version != PIPELINE_VERSION


def run_dir(run_id: str) -> Path:
    """Folder of ``run_id`` under the runs root."""
    return config.RUNS_ROOT / run_id


def summarise(run_id: str) -> RunSummary | None:
    """Summary of a run for the run list, or None if it has no ingest report."""
    d = run_dir(run_id)
    report = read_json(d / "00_ingest_report.json", default=None)
    if not isinstance(report, dict):
        return None
    tables = report.get("tables") or [{}]
    first = tables[0] if tables else {}
    review = read_json(d / "07_l2_human_review.json", default={}) or {}
    sealed_doc = read_json(d / "07_l2_sealed_rule_pack.json", default={}) or {}
    return RunSummary(
        run_id=run_id,
        table_name=str(first.get("table_name") or "(unnamed)"),
        table_id=str(first.get("table_id") or ""),
        rows=int(first.get("row_count") or 0),
        cols=int(first.get("column_count") or 0),
        pipeline_version=str(report.get("pipeline_version") or ""),
        n_candidates=len(review.get("rules") or []),
        sealed=bool(sealed_doc.get("sealed")),
        ingested_at=str(report.get("ingested_at") or "")[:19].replace("T", " "),
    )


def list_runs() -> list[RunSummary]:
    """Every run directory that has at least an ingest report, newest first."""
    if not config.RUNS_ROOT.exists():
        return []
    out = []
    for d in config.RUNS_ROOT.iterdir():
        if not d.is_dir():
            continue
        summary = summarise(d.name)
        if summary is not None:
            out.append(summary)
    out.sort(key=lambda s: s.ingested_at, reverse=True)
    return out


def ingest(raw_bytes: bytes, filename: str, seed: int | None = None) -> str:
    """Stage 0. Returns the run_id.

    Identity is ``sha256(file, seed, pipeline_version)``, so the same file at the
    same seed lands in the same run directory and its artefacts are shared rather
    than duplicated.
    """
    from verity_builder.ingest.loader import run_ingest

    seed = config.DEFAULT_SEED if seed is None else int(seed)
    snapshot_id = hashlib.sha256(raw_bytes).hexdigest()
    run_id = compute_run_id(snapshot_id, seed, PIPELINE_VERSION)
    run_ingest(
        raw_bytes=raw_bytes,
        original_filename=filename,
        upload_dir=config.UPLOAD_DIR,
        runs_root=config.RUNS_ROOT,
        run_id=run_id,
    )
    return run_id


def delete(run_id: str) -> bool:
    """Remove a run directory and its export artefacts."""
    summary = summarise(run_id)
    if summary is None:
        return False

    shutil.rmtree(run_dir(run_id), ignore_errors=True)

    exports_dir = config.EXPORT_DIR
    if exports_dir.exists():
        for path in exports_dir.glob(f"{run_id}*"):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
    return True


def table_of(run_id: str) -> tuple[str, str]:
    """``(table_id, table_name)`` of the run's first table."""
    report = read_json(run_dir(run_id) / "00_ingest_report.json", default={}) or {}
    tables = report.get("tables") or []
    if not tables:
        return "", ""
    return str(tables[0].get("table_id") or ""), str(tables[0].get("table_name") or "")
