# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Cross-row / cross-table executors: functional dependency and referential.

FD          ``FD({lhs...} → rhs)`` — a LHS group that maps to more than one
            distinct RHS value violates the dependency.
REFERENTIAL ``EVERY t.fk IN (SELECT pk FROM parent)`` — child values absent from
            the parent column are orphans.
"""

from __future__ import annotations

import re

from verity_builder.execution.executors._common import (
    ExecContext,
    ExecOutcome,
    _existing_columns,
    q,
    row_count,
    sample_rows,
    view_of,
    violating_row_ids,
)
from verity_builder.execution.tables import resolve_table_id

# A functional dependency is one idea, but the oracle writes it in many notations —
# canonical FD(), a SQL anti-join, a window count, or quantified prose. Each parses
# to the same (lhs, rhs), and every one of them compiles to the same GROUP BY check,
# so recognising the notation is the whole difference between "not executable" and a
# real verdict.
_FD_FORMS = (
    # FD({a, b} → c) and FD(a → c)
    re.compile(r"\bFD\(\s*\{?(?P<lhs>[^{}()]+?)\}?\s*(?:→|->)\s*(?P<rhs>[^{}(),]+?)\s*\)", re.IGNORECASE),
    # FD(a, b) — two-argument shorthand, last argument is the dependent
    re.compile(r"\bFD\(\s*(?P<lhs>[^{}()→]+?)\s*,\s*(?P<rhs>[^{}(),→]+?)\s*\)", re.IGNORECASE),
    # NOT EXISTS (SELECT ... GROUP BY a HAVING COUNT(DISTINCT c) > 1)
    re.compile(
        r"GROUP\s+BY\s+(?P<lhs>[^()]+?)\s+HAVING\s+COUNT\s*\(\s*DISTINCT\s+"
        r"(?P<rhs>[^()]+?)\s*\)\s*>\s*1",
        re.IGNORECASE,
    ),
    # COUNT(DISTINCT c) OVER (PARTITION BY a) = 1
    re.compile(
        r"COUNT\s*\(\s*DISTINCT\s+(?P<rhs>[^()]+?)\s*\)\s*OVER\s*\(\s*PARTITION\s+BY\s+"
        r"(?P<lhs>[^()]+?)\s*\)\s*=\s*1",
        re.IGNORECASE,
    ),
    # MIN(c) OVER (PARTITION BY a) = MAX(c) OVER (PARTITION BY a) — "one value per
    # group" said with extremes instead of a distinct count.
    re.compile(
        r"MIN\s*\(\s*(?P<rhs>[^()]+?)\s*\)\s*OVER\s*\(\s*PARTITION\s+BY\s+"
        r"(?P<lhs>[^()]+?)\s*\)\s*=\s*MAX\s*\(",
        re.IGNORECASE,
    ),
    # FOR ALL groups grouped by (a, b): COUNT(DISTINCT c) = 1
    re.compile(
        r"GROUPED\s+BY\s*\(\s*(?P<lhs>[^()]+?)\s*\)\s*:\s*COUNT\s*\(\s*DISTINCT\s+"
        r"(?P<rhs>[^()]+?)\s*\)\s*=\s*1",
        re.IGNORECASE,
    ),
    # FOR ALL x IN DISTINCT(a): COUNT(DISTINCT c WHERE a = x) = 1
    re.compile(
        r"IN\s+DISTINCT\s*\(\s*(?P<lhs>[^()]+?)\s*\)\s*:\s*COUNT\s*\(\s*DISTINCT\s+"
        r"(?P<rhs>[^\s()]+)",
        re.IGNORECASE,
    ),
    # NOT EXISTS (SELECT 1 FROM t t1 JOIN t t2 ON t1.a = t2.a WHERE t1.c != t2.c)
    re.compile(r"ON\s+\w+\.(?P<lhs>\w+)\s*=\s*\w+\.\w+\s+WHERE\s+\w+\.(?P<rhs>\w+)\s*(?:!=|<>)", re.IGNORECASE),
    # FOR ALL rows r1, r2: IF (r1.a = r2.a AND r1.b = r2.b) THEN r1.c = r2.c
    # (also the IMPLIES spelling, with or without parentheses around each side)
    re.compile(r":\s*(?:IF\s*)?\(?(?P<lhs>.+?)\)?\s*(?:THEN|IMPLIES)\s*\(?\s*\w+\.(?P<rhs>\w+)\s*=", re.IGNORECASE),
)

#: Inside a tuple-pair antecedent, the equalities that make up the LHS.
_PAIR_EQ = re.compile(r"\w+\.(\w+)\s*=\s*\w+\.\1\b")


def _columns(text: str) -> list[str]:
    """Split an LHS into bare column names, dropping table aliases and braces."""
    out = []
    for part in str(text).replace("{", "").replace("}", "").split(","):
        name = part.strip().strip('"').strip()
        if "." in name:
            name = name.rsplit(".", 1)[1]
        if name and name.upper() not in ("AND", "OR", "1"):
            out.append(name)
    return out


def parse_fd(predicate: str) -> tuple[list[str], str] | None:
    """Recognise a functional dependency in any notation; return ``(lhs, rhs)``.

    Returns ``None`` when the predicate is not an FD, which is what the engine's
    classifier keys on.
    """
    text = str(predicate or "")
    for pattern in _FD_FORMS:
        m = pattern.search(text)
        if not m:
            continue
        raw_lhs = m.group("lhs")
        # A tuple-pair antecedent lists its LHS as r1.a = r2.a AND r1.b = r2.b.
        pairs = _PAIR_EQ.findall(raw_lhs)
        lhs = pairs if pairs else _columns(raw_lhs)
        rhs = _columns(m.group("rhs"))
        if lhs and rhs:
            return lhs, rhs[0]
    return None


# EVERY <ftable>.<fcol> IN (SELECT <tcol> FROM <ttable>)
_REF = re.compile(
    r"EVERY\s+(?:([^\s.]+)\.)?([^\s.]+)\s+IN\s*\(\s*SELECT\s+(\S+)\s+FROM\s+(\S+)\s*\)",
    re.IGNORECASE,
)


def run_fd(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Check a functional dependency: rows that agree on the left side must agree on the right."""
    predicate = str(rule.get("formal_predicate") or "")
    parsed = parse_fd(predicate)
    if parsed is None:
        return ExecOutcome("fd", "NOT_EXECUTABLE", message="Could not parse FD predicate.")
    lhs, rhs = parsed
    # A column the table does not have is a fact about the rule, not an engine
    # failure, so it is worth more than a binder error the reviewer has to decode.
    present = _existing_columns(ctx, table_id)
    missing = [c for c in [*lhs, rhs] if c not in present]
    if present and missing:
        return ExecOutcome(
            "fd",
            "NOT_EXECUTABLE",
            message=f"This table has no column named {', '.join(missing)}.",
        )
    view = view_of(ctx, table_id)
    keys = ", ".join(q(c) for c in lhs)
    bad_groups = f"SELECT {keys} FROM {view} GROUP BY {keys} HAVING COUNT(DISTINCT {q(rhs)}) > 1"
    sql = f"SELECT row_id FROM {view} WHERE ({keys}) IN ({bad_groups})"
    try:
        row_ids = violating_row_ids(ctx, sql)
    except Exception as exc:
        return ExecOutcome("fd", "ERROR", message=str(exc))
    n_rows = row_count(ctx, table_id)
    return ExecOutcome(
        "fd",
        "FAIL" if row_ids else "PASS",
        n_rows_checked=n_rows,
        n_violations=len(row_ids),
        sample_violations=sample_rows(ctx, table_id, row_ids, [*lhs, rhs]),
        message="" if not row_ids else f"{{{', '.join(lhs)}}} → {rhs} violated in {len(row_ids)} rows.",
        rendered_sql=sql,
    )


def run_referential(rule: dict, table_id: str, ctx: ExecContext) -> ExecOutcome:
    """Check that every non-null value of a column occurs in the referenced table's column."""
    predicate = str(rule.get("formal_predicate") or "")
    m = _REF.search(predicate)
    if not m:
        return ExecOutcome("referential", "NOT_EXECUTABLE", message="Could not parse referential predicate.")
    from_col, to_col, to_table_ref = m.group(2), m.group(3), m.group(4)
    parent_id = resolve_table_id(to_table_ref, ctx.paths, ctx.name_to_id)
    if parent_id is None:
        return ExecOutcome(
            "referential",
            "NOT_EXECUTABLE",
            message=f"Parent table '{to_table_ref}' not found in this run.",
        )
    child = view_of(ctx, table_id)
    parent = view_of(ctx, parent_id)
    sql = (
        f"SELECT row_id FROM {child} "
        f"WHERE {q(from_col)} IS NOT NULL AND {q(from_col)} NOT IN "
        f"(SELECT {q(to_col)} FROM {parent} WHERE {q(to_col)} IS NOT NULL)"
    )
    try:
        row_ids = violating_row_ids(ctx, sql)
    except Exception as exc:
        return ExecOutcome("referential", "ERROR", message=str(exc))
    n_rows = row_count(ctx, table_id)
    return ExecOutcome(
        "referential",
        "FAIL" if row_ids else "PASS",
        n_rows_checked=n_rows,
        n_violations=len(row_ids),
        sample_violations=sample_rows(ctx, table_id, row_ids, [from_col]),
        message=""
        if not row_ids
        else f"{len(row_ids)} orphan rows: {from_col} not in {ctx.id_to_name.get(parent_id, parent_id)}.{to_col}.",
        rendered_sql=sql,
    )
