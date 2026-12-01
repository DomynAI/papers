# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Rule-execution engine.

Loads the sealed rule pack, runs every rule against the run's canonical tables
(augmented with a positional ``row_id``), and aggregates per-rule verdicts into
an :class:`ExecutionReport`. Dispatch is by inspecting the predicate text, since
the sealed pack carries no structured family tag.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import duckdb

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.execution.executors import aggregate, relational, row_level, temporal
from verity_builder.execution.executors._common import ExecContext, ExecOutcome, q
from verity_builder.execution.schemas import (
    ARTEFACT_VIOLATION_REPORT,
    ExecutionReport,
    RuleVerdict,
)
from verity_builder.execution.tables import (
    load_ingest_maps,
    materialize_with_row_id,
    resolve_table_id,
)

SEALED_RULE_PACK = "07_l2_sealed_rule_pack.json"
_WORK_SUBDIR = ".exec_tmp"

_REF = re.compile(r"\bEVERY\b|\bIN\s*\(\s*SELECT\b", re.IGNORECASE)
_TEMPORAL = re.compile(r"\b(MONOTONIC|CALENDAR_ALIGNED|TEMPORAL_FREQUENCY)\s*\(", re.IGNORECASE)


def classify_predicate(predicate: str) -> str:
    """Map a formal predicate to an executor key."""
    p = (predicate or "").strip()
    if not p:
        return "none"
    # Ask the FD parser rather than testing for a literal "FD(": the same dependency
    # arrives as a SQL anti-join, a window count, or quantified prose, and routing
    # those to the row-level or cardinality executors reports them unexecutable.
    if relational.parse_fd(p) is not None:
        return "fd"
    if _TEMPORAL.search(p):
        return "temporal_macro"
    if _REF.search(p):
        return "referential"
    # Use a compact, space-insensitive form for the substring tests below.
    compact = p.replace(" ", "").upper()
    if "COUNT(DISTINCT" in compact:
        return "uniqueness" if "COUNT(*)" in compact else "cardinality"
    if "COUNT(CASE" in compact:
        return "near_null"
    if "COUNT(" in compact:
        return "aggregate_other"
    return "sql_row"


def _dispatch(executor: str, rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    if executor == "sql_row":
        return row_level.run(rule, table_id, ctx)
    if executor == "uniqueness":
        return aggregate.run_uniqueness(rule, table_id, ctx)
    if executor == "cardinality":
        return aggregate.run_cardinality(rule, table_id, ctx)
    if executor == "near_null":
        return aggregate.run_near_null(rule, table_id, ctx)
    if executor == "fd":
        return relational.run_fd(rule, table_id, ctx)
    if executor == "referential":
        return relational.run_referential(rule, table_id, ctx)
    if executor == "temporal_macro":
        return temporal.run(rule, table_id, ctx)
    if executor == "none":
        return ExecOutcome("none", "NOT_EXECUTABLE", message="Documentation-only rule (empty predicate).")
    return ExecOutcome("none", "NOT_EXECUTABLE", message=f"Unsupported aggregate predicate ({executor}).")


def execute_rule(rule: dict, ctx: ExecContext) -> RuleVerdict:
    """Run one rule's predicate against its table and return the verdict.

    A failure inside an executor becomes an ERROR verdict, so one rule never aborts the run.
    """
    rule_id = str(rule.get("rule_id") or "")
    predicate = str(rule.get("formal_predicate") or "")
    columns = list(rule.get("columns") or [])
    base: dict[str, Any] = dict(
        rule_id=rule_id,
        table=str(rule.get("table") or ""),
        columns=columns,
        rule_type=str(rule.get("rule_type") or ""),
        formal_predicate=predicate,
        natural_language=str(rule.get("natural_language") or ""),
    )

    table_id = resolve_table_id(str(rule.get("table") or ""), ctx.paths, ctx.name_to_id)
    if table_id is None:
        return RuleVerdict(
            **base, status="NOT_EXECUTABLE", executor="none", message=f"Table '{rule.get('table')}' not found in run."
        )

    executor_key = classify_predicate(predicate)
    try:
        outcome = _dispatch(executor_key, rule, table_id, ctx)
    except Exception as exc:
        outcome = ExecOutcome(executor_key, "ERROR", message=f"{type(exc).__name__}: {exc}")

    rate = (outcome.n_violations / outcome.n_rows_checked) if outcome.n_rows_checked else 0.0
    return RuleVerdict(
        **base,
        status=outcome.status,  # pyright: ignore[reportArgumentType]
        executor=outcome.executor,
        n_rows_checked=outcome.n_rows_checked,
        n_violations=outcome.n_violations,
        violation_rate=round(rate, 6),
        sample_violations=outcome.sample_violations,
        message=outcome.message,
        rendered_sql=outcome.rendered_sql,
    )


def _load_sealed_rules(run_dir: Path) -> list[dict]:
    path = run_dir / SEALED_RULE_PACK
    if not path.exists():
        raise FileNotFoundError(f"Sealed rule pack not found: {path}")
    doc = json.loads(path.read_text())
    if not doc.get("sealed"):
        raise ValueError("Rule pack exists but is not sealed.")
    return list(doc.get("rules") or [])


def run_execution(run_dir: Path, seed: int, sample_n: int = 20) -> ExecutionReport:
    """Execute every sealed rule against the run's data and return the report."""
    run_dir = Path(run_dir)
    rules = _load_sealed_rules(run_dir)
    name_to_id, id_to_name, known_tables = load_ingest_maps(run_dir)

    work_dir = run_dir / _WORK_SUBDIR
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    paths = materialize_with_row_id(run_dir, work_dir)

    conn = duckdb.connect(":memory:")
    conn.execute("SET threads=1")
    conn.execute("SET memory_limit='2GB'")
    views: dict[str, str] = {}
    for tid, path in paths.items():
        view = f"tbl_{tid}".replace("-", "_")
        conn.execute(f"CREATE VIEW {q(view)} AS SELECT * FROM read_parquet('{path.as_posix()}')")
        views[tid] = q(view)

    ctx = ExecContext(
        conn=conn,
        paths=paths,
        name_to_id=name_to_id,
        id_to_name=id_to_name,
        known_tables=known_tables,
        views=views,
        sample_n=sample_n,
    )

    verdicts = [execute_rule(rule, ctx) for rule in rules]

    conn.close()
    shutil.rmtree(work_dir, ignore_errors=True)

    counts_by_status: dict[str, int] = {}
    counts_by_executor: dict[str, int] = {}
    total_violations = 0
    for v in verdicts:
        counts_by_status[v.status] = counts_by_status.get(v.status, 0) + 1
        counts_by_executor[v.executor] = counts_by_executor.get(v.executor, 0) + 1
        total_violations += v.n_violations

    return ExecutionReport(
        pipeline_version=PIPELINE_VERSION,
        run_id=run_dir.name,
        seed=seed,
        n_rules=len(verdicts),
        counts_by_status=counts_by_status,
        counts_by_executor=counts_by_executor,
        total_violations=total_violations,
        verdicts=verdicts,
    )


def run_and_save(run_dir: Path, seed: int, sample_n: int = 20) -> ExecutionReport:
    """Run execution and persist ``08_violation_report.json`` to *run_dir*.

    The JSON file is the source of truth for downstream stages; callers that also
    track artefacts may additionally register it in the artefact repository.
    """
    run_dir = Path(run_dir)
    report = run_execution(run_dir, seed, sample_n=sample_n)
    (run_dir / ARTEFACT_VIOLATION_REPORT).write_text(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    return report
