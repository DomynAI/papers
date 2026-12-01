# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Executable SQL generation for L2 rule catalogs.

Converts LLM-generated formal_predicate expressions into canonical,
runnable SQL that returns violating rows (never scalar booleans).

Entry points:
  generate_sql(rule)          -> dict with executable_sql + metadata fields
  enrich_catalog(catalog)     -> int  (number of rules enriched, mutates in place)
  enrich_catalog_file(path)   -> int  (read/enrich/write, idempotent)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Column names that identify a row — filtered out of DC ON conditions
IDENTITY_COLS = {
    "id",
    "row_id",
    "rowid",
    "repo_id",
    "record_id",
    "patient_id",
    "index",
    "pk",
    "idx",
    "seq",
}

# Categorical columns eligible for lookup tables (single low-cardinality determinant)
LOW_CARD_COLS = {
    "blood_type",
    "admission_type",
    "gender",
    "insurance_provider",
    "medical_condition",
    "language",
    "license",
    "archived",
    "default_branch",
    "type",
    "status",
    "category",
    "region",
    "country",
    "sex",
    "race",
    "condition",
    "department",
}


def _norm(cond: str, a1: str, a2: str) -> str:
    result = re.sub(r"\b" + re.escape(a1) + r"\.", "t1.", cond)
    return re.sub(r"\b" + re.escape(a2) + r"\.", "t2.", result)


def _is_id_cond(part: str, a1: str, a2: str) -> bool:
    c = _norm(part.strip(), a1, a2)
    m = re.match(r"t[12]\.(\w+)\s*<>\s*t[12]\.\1\s*$", c, re.IGNORECASE)
    return bool(m) and m.group(1).lower() in IDENTITY_COLS


def _filter_id(cond: str, a1: str, a2: str) -> str:
    parts = re.split(r"\s+AND\s+", cond, flags=re.IGNORECASE)
    kept = [p for p in parts if not _is_id_cond(p, a1, a2)]
    return " AND ".join(kept) if kept else cond


# Cross-row condition extractor — shared by DC, RANGE_AUDIT, CFD


def _extract_cross_row(pred: str) -> tuple[Any, Any, Any, Any]:
    """Parse a DC or RANGE_AUDIT predicate.

    Returns:
        ``(violation_cond_t1t2, a1, a2, method)``, or ``(None, None, None, reason)``
        when the predicate cannot be parsed.
    """
    pred = pred.strip().rstrip(";").strip()

    # FOR ALL a1, a2 ... NOT (...)
    m = re.search(
        r"FOR\s+ALL\s+(\w+)\s*,\s*(\w+).*?NOT\s*\((.+?)\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        a1, a2, cond = m.group(1), m.group(2), m.group(3).strip()
        return _norm(cond, a1, a2), a1, a2, "FOR_ALL_TRANSPILED"

    # NOT EXISTS (SELECT ... FROM ...)
    m = re.search(
        r"NOT\s+EXISTS\s*\(\s*SELECT\s+\S+\s+FROM\s+(.+)\s*\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if not m:
        return None, None, None, "NO_NOT_EXISTS"
    inner = m.group(1).strip()
    # The outer regex consumed "FROM", so inner starts with the table name.

    # Implicit cross-join: tbl a1, tbl a2 WHERE ...
    imp = re.search(
        r"^\s*\S+\s+(\w+)\s*,\s*\S+\s+(\w+)\s+WHERE\s+(.+)$",
        inner,
        re.DOTALL | re.IGNORECASE,
    )
    if imp:
        a1, a2, wc = imp.group(1), imp.group(2), imp.group(3).strip()
        normed = _norm(wc, a1, a2)
        return _filter_id(normed, a1, a2), a1, a2, "IMPLICIT_JOIN_WHERE"

    # Standard JOIN: tbl [AS] a1 [CROSS] JOIN tbl [AS] a2
    am = re.search(
        r"^\s*\S+\s+(?:AS\s+)?(\w+)\s+(?:CROSS\s+)?JOIN\s+\S+\s+(?:AS\s+)?(\w+)",
        inner,
        re.IGNORECASE,
    )
    if not am:
        return None, None, None, "NO_ALIASES"
    a1, a2 = am.group(1), am.group(2)

    wm = re.search(r"\bWHERE\b(.+)$", inner, re.DOTALL | re.IGNORECASE)
    if wm:
        return _norm(wm.group(1).strip(), a1, a2), a1, a2, "NOT_EXISTS_WHERE"

    om = re.search(r"\bON\b(.+)$", inner, re.DOTALL | re.IGNORECASE)
    if om:
        on_cond = om.group(1).strip()
        if on_cond.startswith("(") and on_cond.endswith(")"):
            on_cond = on_cond[1:-1].strip()
        normed = _norm(on_cond, a1, a2)
        return _filter_id(normed, a1, a2), a1, a2, "NOT_EXISTS_ON"

    return None, None, None, "NO_CLAUSE"


def _gen_fd_afd(rule: dict) -> dict:
    table = rule["table"]
    cols = rule.get("columns", [])
    family = rule["family"]

    if len(cols) < 2:
        col = cols[0] if cols else "col"
        return {
            "executable_sql": (
                f"SELECT {col}, COUNT(*) AS duplicate_count\nFROM {table}\nGROUP BY {col}\nHAVING COUNT(*) > 1"
            ),
            "sql_generation_method": "TEMPLATE_FD_PATTERN_B",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": "Single-column FD/AFD treated as uniqueness",
        }

    dep_col = cols[-1]
    det_cols = cols[:-1]
    ne_op = "IS DISTINCT FROM" if family == "AFD" else "<>"

    # Pattern B — GROUP BY for wide composite keys (4+ determinants)
    if len(det_cols) >= 4:
        det_str = ", ".join(det_cols)
        return {
            "executable_sql": (
                f"SELECT {det_str},\n"
                f"       COUNT(DISTINCT {dep_col}) AS distinct_dep_count\n"
                f"FROM {table}\n"
                f"GROUP BY {det_str}\n"
                f"HAVING COUNT(DISTINCT {dep_col}) > 1"
            ),
            "sql_generation_method": "TEMPLATE_FD_PATTERN_B",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": (
                f"{family}: ({', '.join(det_cols)}) → {dep_col}. Pattern B (GROUP BY) for {len(det_cols)} determinants."
            ),
        }

    # Pattern A — self-join
    join_cond = "\n   AND ".join(f"t1.{c} = t2.{c}" for c in det_cols)
    sql = (
        f"SELECT t1.*\n"
        f"FROM {table} t1\n"
        f"JOIN {table} t2\n"
        f"  ON {join_cond}\n"
        f" AND t1.{dep_col} {ne_op} t2.{dep_col}\n"
        f" AND t1.rowid < t2.rowid"
    )

    lookup_sql = None
    if len(det_cols) == 1 and det_cols[0].lower() in LOW_CARD_COLS:
        dc, lkp = det_cols[0], f"lkp_{table}_{det_cols[0]}_{dep_col}"
        lookup_sql = (
            f"CREATE TABLE IF NOT EXISTS {lkp} AS\n"
            f"SELECT DISTINCT {dc}, {dep_col} FROM {table};\n\n"
            f"-- Validation using lookup (O(N) vs O(N²)):\n"
            f"SELECT t.*\n"
            f"FROM {table} t\n"
            f"LEFT JOIN {lkp} lkp ON t.{dc} = lkp.{dc}\n"
            f"WHERE lkp.{dep_col} IS NULL\n"
            f"   OR t.{dep_col} <> lkp.{dep_col}"
        )

    return {
        "executable_sql": sql,
        "sql_generation_method": "TEMPLATE_FD_PATTERN_A",
        "lookup_table_sql": lookup_sql,
        "execution_context": "PAIR",
        "sql_notes": f"{family}: {det_cols} → {dep_col}",
    }


def _gen_dc(rule: dict) -> dict:
    table = rule["table"]
    pred = rule.get("formal_predicate", "")
    sar = rule.get("structural_agreement_rate", 0.0)
    cols = rule.get("columns", [])

    cond, _a1, _a2, method = _extract_cross_row(pred)

    if cond:
        sql = f"SELECT t1.*\nFROM {table} t1\nJOIN {table} t2\n  ON {cond}\n AND t1.rowid < t2.rowid"
        return {
            "executable_sql": sql,
            "sql_generation_method": "TEMPLATE_DC",
            "lookup_table_sql": None,
            "execution_context": "PAIR",
            "sql_notes": f"DC cross-row violation. Parsed via {method}. SAR={sar}",
        }

    if cols:
        col_cond = " OR ".join(f"t1.{c} <> t2.{c}" for c in cols)
        return {
            "executable_sql": (
                f"SELECT t1.*\nFROM {table} t1\nJOIN {table} t2\n  ON ({col_cond})\n AND t1.rowid < t2.rowid"
            ),
            "sql_generation_method": "TEMPLATE_DC_FALLBACK",
            "lookup_table_sql": None,
            "execution_context": "PAIR",
            "sql_notes": f"Fallback from columns (predicate unparseable: {method}). SAR={sar}",
        }

    return {
        "executable_sql": f"-- Cannot generate SQL for {rule.get('rule_id')}",
        "sql_generation_method": "FAILED",
        "lookup_table_sql": None,
        "execution_context": "TABLE",
        "sql_notes": f"Predicate unparseable ({method}) and no columns",
    }


def _gen_dc_smart(rule: dict) -> dict:
    """DC with extended variant detection before falling through to _gen_dc."""
    pred = rule.get("formal_predicate", "").strip().rstrip(";")
    table = rule["table"]
    cols = rule.get("columns", [])
    pred_up = pred.upper()

    rejection_starts = (
        "NOT APPLICABLE",
        "CANNOT_FORMALIZE",
        "CANNOT FORMALIZE",
        "ASSERT AFD",
        "REJECTED:",
        "SEMANTICALLY INCOHERENT",
    )
    if any(pred_up.startswith(rs) for rs in rejection_starts):
        if cols:
            col_cond = " OR ".join(f"t1.{c} <> t2.{c}" for c in cols)
            return {
                "executable_sql": (
                    f"SELECT t1.*\nFROM {table} t1\nJOIN {table} t2\n  ON ({col_cond})\n AND t1.rowid < t2.rowid"
                ),
                "sql_generation_method": "TEMPLATE_DC_FALLBACK",
                "lookup_table_sql": None,
                "execution_context": "PAIR",
                "sql_notes": "LLM-rejected predicate; column-based fallback used",
            }
        return {
            "executable_sql": f"-- Unformalized predicate for {rule.get('rule_id')}",
            "sql_generation_method": "PREDICATE_REJECTED",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": f"LLM predicate was rejected: {pred[:80]}",
        }

    # Window function: COUNT(...) OVER (PARTITION BY ...) <= 1
    win_m = re.search(
        r"(COUNT\s*\([^)]*\)\s+OVER\s*\(PARTITION\s+BY\s+[^)]+\))\s*(?:<=\s*1|=\s*1)",
        pred,
        re.IGNORECASE,
    )
    if win_m:
        full_win = win_m.group(1)
        where_m = re.search(r"\bWHERE\b(.+)$", pred, re.DOTALL | re.IGNORECASE)
        where_part = f"  WHERE {where_m.group(1).strip()}\n" if where_m else ""
        return {
            "executable_sql": (
                f"SELECT *\nFROM (\n  SELECT *, {full_win} AS _chk\n  FROM {table}\n{where_part}) t\nWHERE _chk > 1"
            ),
            "sql_generation_method": "TEMPLATE_DC_WINDOW",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": "DC via window function wrap",
        }

    # Uniqueness: COUNT(*) = COUNT(DISTINCT col)
    uniq_m = re.match(
        r"COUNT\s*\(\s*[\w*]+\s*\)\s*={1,2}\s*COUNT\s*\(DISTINCT\s+(.+?)\)\s*$",
        pred,
        re.IGNORECASE,
    )
    if uniq_m:
        dup_cols = [c.strip() for c in uniq_m.group(1).strip().split(",")]
        cols_str = ", ".join(dup_cols)
        return {
            "executable_sql": (
                f"SELECT {cols_str}, COUNT(*) AS dup_count\nFROM {table}\nGROUP BY {cols_str}\nHAVING COUNT(*) > 1"
            ),
            "sql_generation_method": "TEMPLATE_DC_UNIQUENESS",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": "DC expressed as a uniqueness check",
        }

    # GROUP BY inside NOT EXISTS
    grpby_m = re.search(
        r"NOT\s+EXISTS\s*\(\s*SELECT\s+(\S+)\s+FROM\s+\S+\s+GROUP\s+BY\s+(.+?)\s+HAVING\s+(.+?)\s*\)",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if grpby_m:
        grp_cols = grpby_m.group(2).strip()
        having_cond = grpby_m.group(3).strip()
        return {
            "executable_sql": (
                f"SELECT {grp_cols}, {having_cond} AS violation_count\n"
                f"FROM {table}\n"
                f"GROUP BY {grp_cols}\n"
                f"HAVING {having_cond}"
            ),
            "sql_generation_method": "TEMPLATE_DC_GROUPBY",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": "DC via GROUP BY NOT EXISTS — returns violating groups",
        }

    # FOR ALL IF THEN (FD-like)
    ifthen_m = re.search(
        r"FOR\s+ALL\s+rows?\s+(\w+)\s*,\s*(\w+).*?IF\s+\((.+?)\)\s+THEN\s+\((.+?)\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if ifthen_m:
        a1, a2 = ifthen_m.group(1), ifthen_m.group(2)
        if_cond = ifthen_m.group(3).strip()
        then_cond = ifthen_m.group(4).strip()
        then_neg = re.sub(r"\s*=\s*", " <> ", then_cond, count=1)
        violation_cond = _norm(f"({if_cond}) AND ({then_neg})", a1, a2)
        return {
            "executable_sql": (
                f"SELECT t1.*\nFROM {table} t1\nJOIN {table} t2\n  ON {violation_cond}\n AND t1.rowid < t2.rowid"
            ),
            "sql_generation_method": "TEMPLATE_DC_IF_THEN",
            "lookup_table_sql": None,
            "execution_context": "PAIR",
            "sql_notes": "DC/FD expressed as FOR ALL IF THEN",
        }

    # Extended FOR ALL (pairs/NOT)
    for_all_m = re.search(
        r"FOR\s+ALL\s+(?:pairs\s+of\s+distinct\s+rows\s*\()?\s*(\w+)\s*,\s*(\w+)\s*\)?.*?NOT\s*\((.+?)\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if for_all_m:
        a1, a2, cond = for_all_m.group(1), for_all_m.group(2), for_all_m.group(3).strip()
        return {
            "executable_sql": (
                f"SELECT t1.*\nFROM {table} t1\nJOIN {table} t2\n  ON {_norm(cond, a1, a2)}\n AND t1.rowid < t2.rowid"
            ),
            "sql_generation_method": "TEMPLATE_DC",
            "lookup_table_sql": None,
            "execution_context": "PAIR",
            "sql_notes": "DC FOR ALL (extended pattern) transpiled to self-join",
        }

    # Bare cross-row condition (r1./r2. aliases but no NOT EXISTS/FOR ALL)
    has_cross_row = bool(re.search(r"\b(?:r1|r2|a|b)\.\w+", pred, re.IGNORECASE))
    if has_cross_row and "NOT EXISTS" not in pred_up:
        aliases = re.findall(r"\b(\w+)\.\w+", pred)
        unique_aliases = list(dict.fromkeys(aliases))
        if len(unique_aliases) >= 2:
            a1, a2 = unique_aliases[0], unique_aliases[1]
            normed = _norm(pred, a1, a2)
            not_m = re.match(r"NOT\s*\((.+)\)\s*$", normed, re.DOTALL | re.IGNORECASE)
            violation_cond = not_m.group(1).strip() if not_m else normed
            return {
                "executable_sql": (
                    f"SELECT t1.*\nFROM {table} t1\nJOIN {table} t2\n  ON {violation_cond}\n AND t1.rowid < t2.rowid"
                ),
                "sql_generation_method": "TEMPLATE_DC",
                "lookup_table_sql": None,
                "execution_context": "PAIR",
                "sql_notes": "DC: bare cross-row condition wrapped in self-join",
            }

    # Row-level predicate mis-labelled as DC
    has_any_alias = bool(re.search(r"\b(?:t1|t2|r1|r2|a|b)\.", pred, re.IGNORECASE))
    if not has_any_alias and "NOT EXISTS" not in pred_up and "FOR ALL" not in pred_up:
        return _gen_row_filter({**rule, "family": "RANGE"})

    return _gen_dc(rule)


def _gen_range_audit(rule: dict) -> dict:
    pred = rule.get("formal_predicate", "").strip().rstrip(";")
    pred_up = pred.upper()

    if "NOT EXISTS" in pred_up or "FOR ALL" in pred_up:
        return _gen_dc_smart(rule)

    if re.match(r"COUNT\s*\(DISTINCT", pred, re.IGNORECASE):
        return _gen_cardinality(rule)

    if re.search(r"\bOVER\b.*\bPARTITION\s+BY\b", pred, re.IGNORECASE):
        return _gen_dc_smart(rule)

    if pred_up.startswith("ASSERT"):
        return {
            "executable_sql": f"-- ASSERT predicate requires manual conversion: {pred[:120]}",
            "sql_generation_method": "ASSERT_UNPARSEABLE",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": "ASSERT-style predicate cannot be auto-converted to violation query",
        }

    if "IS NOT NULL" in pred_up and not re.search(r"[<>]", pred):
        return _gen_row_filter({**rule, "family": "COMPLETENESS"})

    return _gen_row_filter({**rule, "family": "RANGE"})


def _gen_row_filter(rule: dict) -> dict:
    table = rule["table"]
    pred = rule.get("formal_predicate", "").strip().rstrip(";").strip()
    cols = rule.get("columns", [])
    family = rule["family"]

    if not pred:
        return {
            "executable_sql": f"-- Empty predicate for {rule.get('rule_id')}",
            "sql_generation_method": "FAILED",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": "Empty predicate",
        }

    if family == "COMPLETENESS":
        col = cols[0] if cols else pred.split()[0]
        return {
            "executable_sql": f"SELECT *\nFROM {table}\nWHERE {col} IS NULL",
            "sql_generation_method": "TEMPLATE_COMPLETENESS",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": f"COMPLETENESS: rows where {col} is missing",
        }

    method = f"TEMPLATE_{family}"
    short = pred[:80] + ("..." if len(pred) > 80 else "")
    return {
        "executable_sql": f"SELECT *\nFROM {table}\nWHERE NOT ({pred})",
        "sql_generation_method": method,
        "lookup_table_sql": None,
        "execution_context": "ROW",
        "sql_notes": f"{family} violation: NOT ({short})",
    }


def _gen_uniqueness(rule: dict) -> dict:
    table = rule["table"]
    cols = rule.get("columns", [])
    if not cols:
        return {
            "executable_sql": f"-- No columns for {rule.get('rule_id')}",
            "sql_generation_method": "FAILED",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": "No columns defined",
        }
    cols_str = ", ".join(cols)
    return {
        "executable_sql": (
            f"SELECT {cols_str}, COUNT(*) AS duplicate_count\nFROM {table}\nGROUP BY {cols_str}\nHAVING COUNT(*) > 1"
        ),
        "sql_generation_method": "TEMPLATE_UNIQUENESS",
        "lookup_table_sql": None,
        "execution_context": "TABLE",
        "sql_notes": f"UNIQUENESS: duplicate rows on ({cols_str})",
    }


def _gen_cardinality(rule: dict) -> dict:
    table = rule["table"]
    cols = rule.get("columns", [])
    pred = rule.get("formal_predicate", "")
    if not cols:
        return {
            "executable_sql": f"-- No columns for {rule.get('rule_id')}",
            "sql_generation_method": "FAILED",
            "lookup_table_sql": None,
            "execution_context": "TABLE",
            "sql_notes": "No columns defined",
        }
    col = cols[0]
    m = re.search(r"<=\s*(\d+)", pred)
    if m:
        n = int(m.group(1))
        sql = (
            f"SELECT COUNT(DISTINCT {col}) AS actual_distinct_count,\n"
            f"       {n} AS allowed_max\n"
            f"FROM {table}\n"
            f"HAVING COUNT(DISTINCT {col}) > {n}"
        )
        notes = f"CARDINALITY: {col} must have ≤{n} distinct values"
    else:
        sql = f"SELECT {col}, COUNT(*) AS cnt\nFROM {table}\nGROUP BY {col}\nORDER BY cnt DESC"
        notes = f"CARDINALITY: distinct value listing for {col}"
    return {
        "executable_sql": sql,
        "sql_generation_method": "TEMPLATE_CARDINALITY",
        "lookup_table_sql": None,
        "execution_context": "TABLE",
        "sql_notes": notes,
    }


def _gen_cfd(rule: dict) -> dict:
    table = rule["table"]
    cols = rule.get("columns", [])
    pred = rule.get("formal_predicate", "").strip().rstrip(";")
    pred_up = pred.upper()

    if "NOT EXISTS" in pred_up:
        result = _gen_dc(rule)
        result["sql_generation_method"] = "TEMPLATE_CFD_NOT_EXISTS"
        result["sql_notes"] = "CFD via NOT EXISTS cross-row. " + result.get("sql_notes", "")
        return result

    # FOR ALL rows WHERE <filter>: <window expr> = 1
    m = re.search(
        r"FOR\s+ALL\s+rows?\s+WHERE\s+(.+?):\s*(.+?)\s*=\s*1\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        row_filter = m.group(1).strip()
        window_expr = m.group(2).strip()
        wm = re.search(
            r"(COUNT\s*\(DISTINCT\s+\w+\)\s+OVER\s*\(PARTITION\s+BY\s+[^)]+\))",
            window_expr,
            re.IGNORECASE,
        )
        if wm:
            full_win = wm.group(1)
            sql = (
                f"SELECT *\n"
                f"FROM (\n"
                f"  SELECT *, {full_win} AS _chk\n"
                f"  FROM {table}\n"
                f"  WHERE {row_filter}\n"
                f") t\n"
                f"WHERE _chk > 1"
            )
            return {
                "executable_sql": sql,
                "sql_generation_method": "TEMPLATE_CFD_WINDOW",
                "lookup_table_sql": None,
                "execution_context": "ROW",
                "sql_notes": f"CFD: FOR ALL rows WHERE {row_filter}",
            }

    if len(cols) >= 2:
        result = _gen_fd_afd({**rule, "family": "FD"})
        result["sql_generation_method"] = "TEMPLATE_CFD_AS_FD"
        result["sql_notes"] = "CFD fallback to FD template. " + result.get("sql_notes", "")
        return result

    return {
        "executable_sql": f"SELECT *\nFROM {table}\nWHERE NOT ({pred})",
        "sql_generation_method": "TEMPLATE_CFD_FALLBACK",
        "lookup_table_sql": None,
        "execution_context": "ROW",
        "sql_notes": "CFD: generic row-filter fallback",
    }


def _gen_referential(rule: dict) -> dict:
    table = rule["table"]
    cols = rule.get("columns", [])
    pred = rule.get("formal_predicate", "").strip().rstrip(";")

    # EVERY col IN (SELECT ...) — natural-language IND pattern
    every_m = re.match(
        r"EVERY\s+(?:\w+\.)?([\w.]+)\s+IN\s+\((.+)\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if every_m:
        col = every_m.group(1).strip()
        subquery = every_m.group(2).strip()
        return {
            "executable_sql": f"SELECT *\nFROM {table}\nWHERE {col} NOT IN ({subquery})",
            "sql_generation_method": "TEMPLATE_REFERENTIAL",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": "EVERY keyword transpiled to NOT IN violation query",
        }

    # Simple NOT IN: col IN (SELECT col FROM other)
    notin_m = re.match(
        r"([\w.]+)\s+IN\s+\(SELECT\s+.+\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if notin_m:
        col = notin_m.group(1).strip()
        return {
            "executable_sql": f"SELECT *\nFROM {table}\nWHERE {col} NOT IN ({pred[pred.index('(') :]}",
            "sql_generation_method": "TEMPLATE_REFERENTIAL",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": "IND: NOT IN violation — rows whose column value is absent in reference",
        }

    # NOT EXISTS with LEFT JOIN
    left_m = re.search(
        r"NOT\s+EXISTS\s*\(\s*SELECT\s+\S+\s+FROM\s+(\S+)\s+(\w+)\s+"
        r"LEFT\s+(?:OUTER\s+)?JOIN\s+(\S+)\s+(\w+)\s+ON\s+(.+?)\s+WHERE\s+(.+?)\s*\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if left_m:
        t1, a1, t2, a2 = left_m.group(1), left_m.group(2), left_m.group(3), left_m.group(4)
        join_cond, where_cond = left_m.group(5).strip(), left_m.group(6).strip()
        return {
            "executable_sql": (
                f"SELECT {a1}.*\nFROM {t1} {a1}\nLEFT JOIN {t2} {a2}\n  ON {join_cond}\nWHERE {where_cond}"
            ),
            "sql_generation_method": "TEMPLATE_REFERENTIAL",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": f"REFERENTIAL: LEFT JOIN — rows in {t1} not matched in {t2}",
        }

    # Standard NOT EXISTS (SELECT 1 FROM {table} [alias] WHERE <inner>)
    ne_m = re.search(
        r"NOT\s+EXISTS\s*\(\s*SELECT\s+\S+\s+FROM\s+\S+\s+(?:\w+\s+)?WHERE\s+(.+?)\s*\)\s*$",
        pred,
        re.DOTALL | re.IGNORECASE,
    )
    if ne_m:
        inner_where = ne_m.group(1).strip()
        inner_where = re.sub(r"\blhs\.", "", inner_where, flags=re.IGNORECASE)
        inner_where = re.sub(r"\b[tLrR]\.", "", inner_where, flags=re.IGNORECASE)
        return {
            "executable_sql": f"SELECT *\nFROM {table} t\nWHERE {inner_where}",
            "sql_generation_method": "TEMPLATE_REFERENTIAL",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": "IND/REFERENTIAL: rows violating inclusion dependency",
        }

    if cols:
        col = cols[0]
        return {
            "executable_sql": (
                f"SELECT *\n"
                f"FROM {table}\n"
                f"WHERE {col} IS NOT NULL\n"
                f"  AND {col} NOT IN (SELECT {col} FROM /* reference_table */)"
            ),
            "sql_generation_method": "TEMPLATE_REFERENTIAL_FALLBACK",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": "IND fallback — reference table could not be inferred from predicate",
        }

    return {
        "executable_sql": f"-- Cannot generate SQL for {rule.get('rule_id')}",
        "sql_generation_method": "FAILED",
        "lookup_table_sql": None,
        "execution_context": "ROW",
        "sql_notes": "Referential constraint — predicate unparseable and no columns",
    }


def generate_sql(rule: dict) -> dict:
    """Generate canonical executable SQL for a single rule dict.

    Returns a dict with keys:
      executable_sql, sql_generation_method, lookup_table_sql,
      execution_context, sql_notes
    """
    family = rule.get("family", "")
    pred = rule.get("formal_predicate", "").strip()
    pred_up = pred.upper()

    if family in ("FD", "AFD"):
        return _gen_fd_afd(rule)
    if family == "DC":
        return _gen_dc_smart(rule)
    if family == "RANGE_AUDIT":
        return _gen_range_audit(rule)
    if family == "COMPLETENESS":
        return _gen_row_filter(rule)
    if family in ("RANGE", "FORMAT", "ORDERING", "PFD"):
        return _gen_row_filter(rule)
    if family == "UNIQUENESS":
        return _gen_uniqueness(rule)
    if family == "CARDINALITY":
        return _gen_cardinality(rule)
    if family == "CFD":
        return _gen_cfd(rule)
    if family in ("IND", "REFERENTIAL"):
        return _gen_referential(rule)

    # Unknown family — heuristic routing
    if "NOT EXISTS" in pred_up or "FOR ALL" in pred_up:
        return _gen_dc(rule)
    if "IS NOT NULL" in pred_up and not re.search(r"[<>]", pred):
        return _gen_row_filter({**rule, "family": "COMPLETENESS"})
    if pred:
        table = rule.get("table", "unknown")
        return {
            "executable_sql": f"SELECT *\nFROM {table}\nWHERE NOT ({pred.rstrip(';')})",
            "sql_generation_method": "TEMPLATE_GENERIC",
            "lookup_table_sql": None,
            "execution_context": "ROW",
            "sql_notes": f"Generic negation for unknown family={family!r}",
        }
    return {
        "executable_sql": f"-- No predicate for {rule.get('rule_id')}",
        "sql_generation_method": "FAILED",
        "lookup_table_sql": None,
        "execution_context": "TABLE",
        "sql_notes": f"Unknown family {family!r} with no predicate",
    }


def enrich_catalog(catalog: dict) -> int:
    """Enrich all rules in a catalog dict in place. Returns the number of rules updated.

    Handles both catalog shapes:
      - primary:     {"tiers": {"HARD_CONSTRAINT": [...], ...}}
      - conjectured: {"rules": [...]}
    """
    n_updated = 0

    tiers = catalog.get("tiers")
    if isinstance(tiers, dict):
        for tier_rules in tiers.values():
            if not isinstance(tier_rules, list):
                continue
            for rule in tier_rules:
                if "executable_sql" in rule:
                    continue
                rule.update(generate_sql(rule))
                n_updated += 1

    rules = catalog.get("rules")
    if isinstance(rules, list):
        for rule in rules:
            if "executable_sql" in rule:
                continue
            rule.update(generate_sql(rule))
            n_updated += 1

    return n_updated


def enrich_catalog_file(path: Path) -> int:
    """Add ``executable_sql`` to the rules of an L2 catalogue file that lack it, and write it back.

    Rules that already have ``executable_sql`` are skipped, so running it twice changes nothing.

    Returns:
        The number of rules updated.
    """
    path = Path(path)
    if not path.exists():
        return 0
    try:
        catalog = json.loads(path.read_text())
    except Exception:
        return 0

    n_updated = enrich_catalog(catalog)
    if n_updated:
        path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False))

    return n_updated
