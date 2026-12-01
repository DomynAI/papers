# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Artefact repository: append-only, content-addressed, SQLite-backed."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    insert,
    select,
)
from sqlalchemy.engine import Engine

from verity_builder.core.versioning import PIPELINE_VERSION


class ArtifactConflict(Exception):
    """Raised when a different payload is written to the same (run, stage, name) key."""


@dataclass
class ArtifactRecord:
    """One registered artefact: where it is, its digest and the versions that produced it."""

    run_id: str
    stage_id: str
    artifact_name: str
    schema_version: str
    pipeline_version: str
    path: str
    sha256: str
    bytes: int
    created_at: datetime


_metadata = MetaData()

_artifact_table = Table(
    "artifact",
    _metadata,
    Column("run_id", String, primary_key=True),
    Column("stage_id", String, primary_key=True),
    Column("artifact_name", String, primary_key=True),
    Column("schema_version", String, nullable=False),
    Column("pipeline_version", String, nullable=False),
    Column("path", Text, nullable=False),
    Column("sha256", String(64), nullable=False),
    Column("bytes", Integer, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

_run_table = Table(
    "run",
    _metadata,
    Column("run_id", String, primary_key=True),
    Column("snapshot_id", String, nullable=False),
    Column("global_seed", Integer, nullable=False),
    Column("pipeline_version", String, nullable=False),
    Column("status", String, nullable=False),
    Column("started_at", DateTime, nullable=False),
    Column("finished_at", DateTime, nullable=True),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ArtifactRepository:
    """Append-only registry of run artefacts, keyed on (run, stage, name)."""

    def __init__(self, db_url: str, root: Path) -> None:
        """Open the registry database and create its table if missing.

        Args:
            db_url: SQLAlchemy URL of the registry database.
            root: Folder that holds one directory per run.
        """
        connect_args = {"check_same_thread": False} if "sqlite" in db_url else {}
        self._engine: Engine = create_engine(db_url, connect_args=connect_args)
        self._root = Path(root)
        _metadata.create_all(self._engine)

    def _run_dir(self, run_id: str) -> Path:
        return self._root / run_id

    def put(
        self,
        run_id: str,
        stage: str,
        name: str,
        payload: BaseModel | bytes,
        schema_version: str,
    ) -> ArtifactRecord:
        """Write an artefact; raises ArtifactConflict if key exists with different content."""
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(payload, BaseModel):
            raw = payload.model_dump_json(indent=2).encode()
            suffix = ".json"
        else:
            raw = payload
            suffix = ".bin"

        sha = _sha256_bytes(raw)
        existing = self.get(run_id, stage, name)
        if existing is not None:
            if existing.sha256 != sha:
                raise ArtifactConflict(
                    f"({run_id}, {stage}, {name}) exists with sha={existing.sha256[:8]}, new sha={sha[:8]}"
                )
            return existing

        artifact_path = run_dir / f"{stage}_{name}{suffix}"
        artifact_path.write_bytes(raw)

        now = datetime.now(UTC).replace(tzinfo=None)
        record = ArtifactRecord(
            run_id=run_id,
            stage_id=stage,
            artifact_name=name,
            schema_version=schema_version,
            pipeline_version=PIPELINE_VERSION,
            path=str(artifact_path),
            sha256=sha,
            bytes=len(raw),
            created_at=now,
        )
        with self._engine.begin() as conn:
            conn.execute(
                insert(_artifact_table).values(
                    run_id=record.run_id,
                    stage_id=record.stage_id,
                    artifact_name=record.artifact_name,
                    schema_version=record.schema_version,
                    pipeline_version=record.pipeline_version,
                    path=record.path,
                    sha256=record.sha256,
                    bytes=record.bytes,
                    created_at=record.created_at,
                )
            )
        return record

    def get(self, run_id: str, stage: str, name: str) -> ArtifactRecord | None:
        """Return the record for one artefact, or None if it was never registered."""
        with self._engine.connect() as conn:
            row = conn.execute(
                select(_artifact_table).where(
                    (_artifact_table.c.run_id == run_id)
                    & (_artifact_table.c.stage_id == stage)
                    & (_artifact_table.c.artifact_name == name)
                )
            ).fetchone()
        if row is None:
            return None
        return ArtifactRecord(
            run_id=row.run_id,
            stage_id=row.stage_id,
            artifact_name=row.artifact_name,
            schema_version=row.schema_version,
            pipeline_version=row.pipeline_version,
            path=row.path,
            sha256=row.sha256,
            bytes=row.bytes,
            created_at=row.created_at,
        )

    def list_run(self, run_id: str) -> list[ArtifactRecord]:
        """Return every registered artefact of a run."""
        with self._engine.connect() as conn:
            rows = conn.execute(select(_artifact_table).where(_artifact_table.c.run_id == run_id)).fetchall()
        return [
            ArtifactRecord(
                run_id=r.run_id,
                stage_id=r.stage_id,
                artifact_name=r.artifact_name,
                schema_version=r.schema_version,
                pipeline_version=r.pipeline_version,
                path=r.path,
                sha256=r.sha256,
                bytes=r.bytes,
                created_at=r.created_at,
            )
            for r in rows
        ]

    def verify_integrity(self, run_id: str) -> dict[str, bool]:
        """Re-hash every artefact on disk; returns {stage/name: True|False}."""
        results: dict[str, bool] = {}
        for record in self.list_run(run_id):
            path = Path(record.path)
            key = f"{record.stage_id}/{record.artifact_name}"
            if not path.exists():
                results[key] = False
            else:
                results[key] = _sha256_file(path) == record.sha256
        return results

    def delete_run(self, run_id: str) -> None:
        """Remove all database records for a run (files on disk are handled separately)."""
        with self._engine.begin() as conn:
            conn.execute(delete(_artifact_table).where(_artifact_table.c.run_id == run_id))
            conn.execute(delete(_run_table).where(_run_table.c.run_id == run_id))

    def delete_artifact(self, run_id: str, stage: str, name: str) -> None:
        """Remove a single artefact's DB record (idempotent; files on disk are kept).

        Used to re-register a deterministic, re-runnable stage whose content has
        legitimately changed (e.g. a Level 2 re-run where ``timings_s`` differ),
        so ``put`` can record the new content instead of raising ``ArtifactConflict``.
        """
        with self._engine.begin() as conn:
            conn.execute(
                delete(_artifact_table).where(
                    _artifact_table.c.run_id == run_id,
                    _artifact_table.c.stage_id == stage,
                    _artifact_table.c.artifact_name == name,
                )
            )
