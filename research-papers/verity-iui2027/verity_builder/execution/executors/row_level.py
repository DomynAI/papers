# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Row-level predicates: WHERE-clause assertions that hold for valid rows.

Covers NOT_NULL, RANGE, IN-vocabulary, sign/non-zero, ordering (col_a <= col_b),
no-future-date, boolean-domain, etc. Delegates to ``predicate_eval`` (DuckDB SQL
first, pandas/Python as a fallback for L2 rules written as pandas expressions).
"""

from __future__ import annotations

from verity_builder.execution import predicate_eval
from verity_builder.execution.executors._common import (
    ExecContext,
    ExecOutcome,
    row_count,
    sample_rows,
)


def run(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Evaluate a row-level SQL or Python predicate and report the violating rows."""
    predicate = str(rule.get("formal_predicate") or "")
    columns = list(rule.get("columns") or [])
    tag_col = columns[0] if columns else ""
    paths = {table_id: ctx.paths[table_id]}

    cells = None
    errors: dict[bool, str] = {}
    rendered_sql = ""
    for is_python in (False, True):
        try:
            cells = predicate_eval.evaluate(
                predicate,
                paths,
                tag_col,
                is_python=is_python,
                known_tables=ctx.known_tables,
            )
            if not is_python:
                view_name = f"tbl_{table_id.replace('-', '_')}"
                # The translated form, because that is the query that ran. Showing
                # the original would put a statement in the report that the engine
                # never executed.
                rendered_sql = (
                    f"SELECT row_id FROM {view_name} WHERE NOT ({predicate_eval.normalise_dialect(predicate)})"
                )
            break
        except predicate_eval.PredicateEvalError as exc:
            errors[is_python] = str(exc)
            continue

    if cells is None:
        # SQL is the primary path, so its error is the one that tells the reviewer
        # what to change. The Python fallback's complaint about a predicate written
        # as SQL is noise, and reporting it hides the fixable problem.
        return ExecOutcome(
            executor="row_level",
            status="NOT_EXECUTABLE",
            n_rows_checked=row_count(ctx, table_id),
            message=errors.get(False) or errors.get(True) or "Predicate not executable.",
        )

    row_ids = sorted({int(rid) for rid, _ in cells})
    n_rows = row_count(ctx, table_id)
    return ExecOutcome(
        executor="row_level",
        status="FAIL" if row_ids else "PASS",
        n_rows_checked=n_rows,
        n_violations=len(row_ids),
        sample_violations=sample_rows(ctx, table_id, row_ids, columns),
        rendered_sql=rendered_sql,
    )
