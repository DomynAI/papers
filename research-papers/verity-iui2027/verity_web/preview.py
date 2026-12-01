# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Violation preview: what a predicate actually flags, before it is committed.

The gate the paper argues for. A predicate's executable form stays provisional
until the reviewer has seen a preview of *this* version of it, which prevents the
"sounds right, runs wrong" failure the formalization audit measures.

Execution goes through ``verity_builder.execution.engine.execute_rule`` — the same
code path the Rule Execution stage uses — so a preview and a post-seal run cannot
disagree about what a rule does.
"""

from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from verity_builder.execution.engine import execute_rule
from verity_builder.execution.executors._common import ExecContext, q
from verity_builder.execution.tables import load_ingest_maps, materialize_with_row_id
from verity_web import config

if TYPE_CHECKING:
    from verity_web.reviewlog import Preview

#: Rows shown in the preview well. The true total is always reported separately.
DISPLAY_ROWS = 5
#: Bars in the distribution sparkline.
BUCKETS = 30

_WORK_SUBDIR = ".web_exec"
_contexts: dict[str, RunContext] = {}
_lock = threading.Lock()


@dataclass
class RunContext:
    """An execution context over temporary copies of a run's tables."""

    ctx: ExecContext
    work_dir: Path
    n_rows: dict[str, int]
    snapshot: str


def _snapshot_hash(run_dir: Path) -> str:
    """The table hash the ingest report recorded, so provenance names the data."""
    from verity_web.repo import read_json

    report = read_json(run_dir / "00_ingest_report.json", default={}) or {}
    tables = report.get("tables") or []
    return str(tables[0].get("parquet_sha256") or "")[:12] if tables else ""


def context_for(run_id: str) -> RunContext:
    """One materialised copy and one DuckDB connection per run, reused across previews."""
    with _lock:
        existing = _contexts.get(run_id)
        if existing is not None and existing.work_dir.exists():
            return existing

        run_dir = config.RUNS_ROOT / run_id
        work_dir = run_dir / _WORK_SUBDIR
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        paths = materialize_with_row_id(run_dir, work_dir)
        name_to_id, id_to_name, known_tables = load_ingest_maps(run_dir)

        conn = duckdb.connect(":memory:")
        conn.execute("SET threads=1")
        conn.execute("SET memory_limit='2GB'")
        views, n_rows = {}, {}
        for tid, path in paths.items():
            view = f"tbl_{tid}".replace("-", "_")
            conn.execute(f"CREATE VIEW {q(view)} AS SELECT * FROM read_parquet('{path.as_posix()}')")
            views[tid] = q(view)
            n_rows[tid] = int(conn.execute(f"SELECT COUNT(*) FROM {q(view)}").fetchone()[0])  # pyright: ignore[reportOptionalSubscript]

        record = RunContext(
            ctx=ExecContext(
                conn=conn,
                paths=paths,
                name_to_id=name_to_id,
                id_to_name=id_to_name,
                known_tables=known_tables,
                views=views,
                sample_n=50,
            ),
            work_dir=work_dir,
            n_rows=n_rows,
            snapshot=_snapshot_hash(run_dir),
        )
        _contexts[run_id] = record
        return record


def release(run_id: str) -> None:
    """Drop a run's connection and its materialised copy."""
    with _lock:
        record = _contexts.pop(run_id, None)
    if record is None:
        return
    try:
        record.ctx.conn.close()
    except Exception:
        pass
    shutil.rmtree(record.work_dir, ignore_errors=True)


def _buckets(row_ids: list[int], n_rows: int, n_buckets: int = BUCKETS) -> list[int]:
    """Flagged rows distributed over row order — the sparkline's shape."""
    if not row_ids or n_rows <= 0:
        return [0] * n_buckets
    counts = [0] * n_buckets
    for row_id in row_ids:
        index = min(n_buckets - 1, max(0, int(row_id) * n_buckets // n_rows))
        counts[index] += 1
    return counts


def run_preview(run_id: str, rule: dict) -> dict:
    """Execute one predicate and return the fields the preview well renders.

    The returned dict is written straight into the review log, so a preview
    survives a restart exactly as it was executed.
    """
    record = context_for(run_id)
    verdict = execute_rule(rule, record.ctx)

    samples = list(verdict.sample_violations or [])
    row_ids = [int(r.get("row_id")) for r in samples if r.get("row_id") is not None]  # pyright: ignore[reportArgumentType]
    table_id = record.ctx.name_to_id.get(str(rule.get("table") or ""), str(rule.get("table") or ""))
    n_rows = verdict.n_rows_checked or record.n_rows.get(table_id, 0)

    return {
        "status": verdict.status,
        "n_flagged": int(verdict.n_violations),
        "n_rows": int(n_rows),
        "rows": samples[:DISPLAY_ROWS],
        "buckets": _buckets(row_ids, n_rows),
        "message": str(verdict.message or ""),
        "snapshot": record.snapshot,
        "rendered_sql": str(verdict.rendered_sql or ""),
        "executor": verdict.executor,
    }


#: The three cautions shown under every preview: a preview establishes behaviour,
#: never validity.
def cautions(preview: Preview | None) -> list[str]:
    """Cautions for a completed preview, in the order they should be read."""
    if preview is None:
        return []
    out: list[str] = []
    if preview.failed:
        out.append(
            f"{preview.message or 'The engine could not execute this predicate.'} "
            "Your request and the previous rule are unchanged."
        )
        return out
    if preview.n_flagged == 0:
        out.append("Zero flagged rows shows only that this snapshot contains no violation of the revised form.")
    elif preview.pct > 20.0:
        out.append(
            f"This predicate flags {preview.pct:.1f}% of the table. That may indicate a data "
            f"problem or an incorrect rule."
        )
    out.append("A preview establishes what the predicate does against this snapshot, not whether the rule is right.")
    return out
