# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Safe predicate evaluator for SQL and Python expressions.

SQL path: DuckDB (SELECT-only, 1 thread, 5-second timeout).
Python path: AST safety check + pandas eval.
"""

from __future__ import annotations

import ast
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class PredicateEvalError(Exception):
    """Raised when a predicate cannot be evaluated safely."""


class PredicateTimeout(PredicateEvalError):
    """Raised when evaluation exceeds the time limit."""


_AGGREGATE_FUNCS = re.compile(
    r"\b(COUNT|SUM|AVG|MIN|MAX|STDDEV|VARIANCE|MEDIAN|FIRST|LAST|"
    r"COUNT_DISTINCT|APPROX_COUNT_DISTINCT)\s*\(",
    re.IGNORECASE,
)

_DANGEROUS_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC|EXECUTE|COPY|ATTACH|"
    r"DETACH|INSTALL|LOAD|PRAGMA|IMPORT|EXPORT|"
    r"SET\s+(?!memory_limit|threads|max_expression_depth))\b",
    re.IGNORECASE,
)


#: Functions the oracle writes that DuckDB spells differently. The model drafts in
#: whichever SQL dialect it learned — REGEXP_LIKE is Oracle, MySQL, Snowflake and
#: Spark — and a dialect mismatch is not a fault in the rule, so it is translated
#: rather than reported. ``regexp_matches`` searches, which is what REGEXP_LIKE does.
_DIALECT = (
    (re.compile(r"\bREGEXP_LIKE\s*\(", re.IGNORECASE), "regexp_matches("),
    (re.compile(r"\bRLIKE\s*\(", re.IGNORECASE), "regexp_matches("),
)

#: A single-quoted SQL string literal, doubled quotes included.
_SQL_STRING = re.compile(r"'(?:[^']|'')*'")


def normalise_dialect(predicate: str) -> str:
    """Rewrite a predicate into the SQL DuckDB actually speaks.

    Two rewrites, and the second matters more than it looks. DuckDB does not
    process backslash escapes inside a string literal, so a regex written ``\\\\d``
    — as it would be in Python or JSON — reaches the matcher as *backslash, then
    d*. It compiles, runs, matches nothing, and flags every row in the table. A
    silently wrong answer is worse than the error the function name produced, so
    both are fixed together or neither is.
    """
    out = str(predicate or "")
    for pattern, replacement in _DIALECT:
        out = pattern.sub(replacement, out)
    return _SQL_STRING.sub(lambda m: m.group(0).replace("\\\\", "\\"), out)


def _safe_sql(predicate: str) -> None:
    """Raise PredicateEvalError if the SQL looks dangerous."""
    stripped = predicate.strip()
    if _DANGEROUS_SQL.search(stripped):
        raise PredicateEvalError(f"Predicate contains disallowed SQL statement: {predicate!r}")
    # Only allow WHERE-clause style or aggregate predicates, not full statements
    # starting with SELECT/WITH (those would be full queries, not predicates)
    upper = stripped.upper()
    if upper.startswith("SELECT") or upper.startswith("WITH"):
        raise PredicateEvalError("Predicate must be an expression (not a full SELECT statement).")


def _check_table_references(predicate: str, known_tables: set[str]) -> None:
    """Raise PredicateEvalError if predicate references an unknown table."""
    # Simple heuristic: look for identifiers followed by a dot
    dot_refs = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.", predicate)
    for ref in dot_refs:
        if ref.lower() not in {t.lower() for t in known_tables} and ref.lower() != "t":
            raise PredicateEvalError(f"Predicate references unknown table/alias: {ref!r}")


def _run_with_timeout(fn: Callable[[], Any], timeout_secs: int) -> Any:
    result: list[Any] = [None]
    exc: list[BaseException | None] = [None]

    def worker() -> None:
        try:
            result[0] = fn()
        except Exception as e:
            exc[0] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout_secs)
    if t.is_alive():
        raise PredicateTimeout(f"Predicate evaluation timed out after {timeout_secs}s")
    if exc[0] is not None:
        raise exc[0]
    return result[0]


def evaluate_sql(
    predicate: str,
    parquet_paths: dict[str, Path],
    column: str,
    timeout_secs: int = 5,
    known_tables: set[str] | None = None,
) -> frozenset[tuple[int, str]]:
    """Evaluate a SQL WHERE-clause predicate against Parquet files.

    Returns the set of (row_id, column) pairs that VIOLATE the predicate
    (i.e., rows where `NOT (predicate)` is true).

    For an aggregate predicate, which cannot be evaluated row by row, raises
    PredicateEvalError.

    Args:
        predicate: SQL expression (WHERE-clause style), e.g. ``bmi >= 0 AND bmi <= 100``
        parquet_paths: mapping of table_id → Path to its Parquet file
        column: the column name to tag in the returned (row_id, column) tuples
        timeout_secs: wall-clock timeout per evaluation
        known_tables: if given, table references outside this set are rejected
    """
    # Checked and executed in the same form, so the safety test cannot be passed by
    # text that differs from what reaches the database.
    predicate = normalise_dialect(predicate)
    _safe_sql(predicate)
    if known_tables is not None:
        _check_table_references(predicate, known_tables)

    if _AGGREGATE_FUNCS.search(predicate):
        raise PredicateEvalError(
            "Aggregate predicate cannot be evaluated row-level; falling back to semantic matching."
        )

    def _eval() -> frozenset[tuple[int, str]]:
        conn = duckdb.connect(":memory:")
        conn.execute("SET threads=1")
        conn.execute("SET memory_limit='2GB'")
        conn.execute("SET max_expression_depth=100")

        for table_id, path in parquet_paths.items():
            view_name = f"tbl_{table_id.replace('-', '_')}"
            conn.execute(f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{path.as_posix()}')")

        # Use the first table the predicate evaluates against.
        errors: list[str] = []
        for table_id, path in parquet_paths.items():
            view_name = f"tbl_{table_id.replace('-', '_')}"
            try:
                rows = conn.execute(f"SELECT row_id FROM {view_name} WHERE NOT ({predicate})").fetchall()
                conn.close()
                return frozenset((int(r[0]), column) for r in rows)
            except Exception as exc:
                # Keep why it failed. Swallowing it leaves the caller to report the
                # Python fallback's syntax error for a predicate that is valid SQL,
                # which sends the reviewer looking in the wrong place entirely.
                errors.append(str(exc).strip().splitlines()[0])
                continue

        conn.close()
        raise PredicateEvalError(
            errors[0] if errors else f"Could not evaluate predicate {predicate!r} against any table."
        )

    return _run_with_timeout(_eval, timeout_secs)


_ALLOWED_NAMES = frozenset(
    [
        "len",
        "abs",
        "min",
        "max",
        "round",
        "int",
        "float",
        "str",
        "bool",
        "sum",
        "any",
        "all",
        "isinstance",
        "type",
        "range",
        "enumerate",
        "zip",
        "map",
        "filter",
        "list",
        "dict",
        "set",
        "tuple",
        "True",
        "False",
        "None",
    ]
)

_UNSAFE_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Delete,
)


def _check_python_ast(expr: str) -> None:
    """Raise PredicateEvalError if the Python expression is unsafe."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise PredicateEvalError(f"Syntax error in Python expression: {e}") from e

    for node in ast.walk(tree):
        if isinstance(node, _UNSAFE_NODES):
            raise PredicateEvalError(f"Unsafe AST node in Python expression: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            raise PredicateEvalError("Attribute access is not allowed in Python predicates.")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _ALLOWED_NAMES:
                    raise PredicateEvalError(f"Function call not in allowlist: {node.func.id!r}")
            else:
                raise PredicateEvalError("Only simple function calls (by name) are allowed.")


def evaluate_python(
    expr: str,
    df: pd.DataFrame,
    column: str,
    timeout_secs: int = 5,
) -> frozenset[tuple[int, str]]:
    """Evaluate a Python/pandas expression against a DataFrame.

    Returns (row_id, column) pairs where the expression evaluates to False
    (i.e., the row VIOLATES the rule).

    The expression is evaluated using pandas ``DataFrame.eval``, which
    supports arithmetic/comparison operators and a limited set of functions.
    """
    _check_python_ast(expr)

    def _eval() -> frozenset[tuple[int, str]]:
        try:
            mask = df.eval(expr)
            violating = df.loc[~mask, "row_id"]
            return frozenset((int(rid), column) for rid in violating)
        except Exception as exc:
            raise PredicateEvalError(f"Failed to evaluate Python expression: {exc}") from exc

    return _run_with_timeout(_eval, timeout_secs)


def evaluate(
    predicate: str,
    parquet_paths: dict[str, Path],
    column: str,
    is_python: bool = False,
    timeout_secs: int = 5,
    known_tables: set[str] | None = None,
) -> frozenset[tuple[int, str]]:
    """Evaluate a predicate and return the set of violating (row_id, column) cells.

    Dispatches to SQL or Python evaluator based on ``is_python``.
    On error, re-raises as PredicateEvalError.
    """
    if is_python:
        if not parquet_paths:
            raise PredicateEvalError("No Parquet paths provided for Python eval.")
        df = pd.read_parquet(next(iter(parquet_paths.values())))
        return evaluate_python(predicate, df, column, timeout_secs)
    return evaluate_sql(predicate, parquet_paths, column, timeout_secs, known_tables)
