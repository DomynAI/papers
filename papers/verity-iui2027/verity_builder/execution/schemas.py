# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Result schemas for the rule-execution engine.

A run produces one :class:`RuleVerdict` per sealed rule and aggregates them into
an :class:`ExecutionReport`, persisted as ``08_violation_report.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ARTEFACT_VIOLATION_REPORT = "08_violation_report.json"
VIOLATION_REPORT_SCHEMA_VERSION = "violation_report/1.0"

# PASS            — rule executed, zero violations
# FAIL            — rule executed, one or more violations
# NOT_EXECUTABLE  — predicate could not be turned into an executable check
# ERROR           — execution raised unexpectedly (recorded, never re-raised)
Status = Literal["PASS", "FAIL", "NOT_EXECUTABLE", "ERROR"]


class RuleVerdict(BaseModel):
    """Outcome of executing one rule: status, executor and the violations found."""

    rule_id: str
    table: str = ""
    columns: list[str] = Field(default_factory=list)
    rule_type: str = ""
    formal_predicate: str = ""
    natural_language: str = ""
    status: Status
    executor: str
    n_rows_checked: int = 0
    n_violations: int = 0
    violation_rate: float = 0.0
    sample_violations: list[dict] = Field(default_factory=list)
    message: str = ""
    rendered_sql: str = ""


class ExecutionReport(BaseModel):
    """Stage 7 output: every rule verdict of a run plus totals by status and executor."""

    schema_version: str = VIOLATION_REPORT_SCHEMA_VERSION
    pipeline_version: str
    run_id: str
    seed: int
    n_rules: int
    counts_by_status: dict[str, int] = Field(default_factory=dict)
    counts_by_executor: dict[str, int] = Field(default_factory=dict)
    total_violations: int = 0
    verdicts: list[RuleVerdict] = Field(default_factory=list)
