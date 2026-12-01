# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Dual representation of Level 1 rules: formal predicate and natural-language templates.

Every surviving `Level1Rule` is given two human/machine forms, both produced by
pure deterministic templates: **no LLM at Level 1** (consistent with the Level 0
"no LLM in the pipeline" principle; the descriptions are fully reproducible).

* ``predicate_repr``: a formal DSL form. FD/AFD/PFD/CFD start with ``FD(``, the
  form the execution engine's ``relational.parse_fd`` routes to its FD executor.
  An executable ``NOT EXISTS`` template is appended after `` :: `` so the rule
  engine can run it.
* ``nl_description``: plain English from per-family templates; column names are
  humanised (snake_case → words) and DC predicate atoms are mapped to phrases
  whose wording depends on the column type (numeric vs datetime).
"""

from __future__ import annotations

import re

from .router import ColumnTypeRouter
from .schemas import Level1Rule

# Parses a canonical DC atom: "<lt>.<lcol> <op> <rt>.<rcol>" with lt/rt ∈ {t, t'}.
_ATOM_RE = re.compile(r"\s*(t'?)\.(.+?)\s*(>=|<=|!=|<|>|=)\s*(t'?)\.(.+?)\s*$")

# Operator → English, by column kind (datetime reads as time ordering).
_OP_WORDS_NUMERIC = {
    "<": "less than",
    "<=": "at most",
    ">": "greater than",
    ">=": "at least",
    "=": "equal to",
    "!=": "different from",
}
_OP_WORDS_DATETIME = {
    "<": "earlier than",
    "<=": "no later than",
    ">": "later than",
    ">=": "no earlier than",
    "=": "the same as",
    "!=": "different from",
}
# Operator → SQL (tuple t → alias a, t' → alias b).
_OP_SQL = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "=": "=", "!=": "<>"}


def humanize(col: str) -> str:
    """snake_case / camelCase column name → lowercase words."""
    s = col.replace("_", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return s.strip().lower()


def _join(words: list[str]) -> str:
    return " and ".join(words)


def _fd_dsl(lhs: list[str], rhs: str) -> str:
    return f"FD({', '.join(lhs)} -> {rhs})"


def _fd_not_exists(lhs: list[str], rhs: str) -> str:
    using = ", ".join(lhs)
    return f"NOT EXISTS (SELECT 1 FROM t a JOIN t b USING ({using}) WHERE a.{rhs} <> b.{rhs})"


def fd_predicate_repr(lhs: list[str], rhs: str) -> str:
    """Return the FD in DSL form and as an equivalent SQL NOT EXISTS check."""
    return f"{_fd_dsl(lhs, rhs)} :: {_fd_not_exists(lhs, rhs)}"


def pfd_predicate_repr(lhs: list[str], rhs: str, per_value: float) -> str:
    """Return the PFD in DSL form, with its PerValue score, and as a SQL check."""
    return f"{_fd_dsl(lhs, rhs)} [PFD per_value={per_value:.4f}] :: {_fd_not_exists(lhs, rhs)}"


def cfd_predicate_repr(lhs: list[str], rhs: str, column: str, value: str) -> str:
    """Return the CFD in DSL form and as a SQL check restricted to rows where ``column = value``."""
    where = f"a.{column} = '{value}' AND b.{column} = '{value}'"
    dsl = f"{_fd_dsl(lhs, rhs)} WHERE {column} = '{value}'"
    using = ", ".join(lhs)
    sql = f"NOT EXISTS (SELECT 1 FROM t a JOIN t b USING ({using}) WHERE {where} AND a.{rhs} <> b.{rhs})"
    return f"{dsl} :: {sql}"


def _atom_to_sql(atom: str) -> str:
    m = _ATOM_RE.match(atom)
    if not m:
        return atom
    lt, lcol, op, rt, rcol = m.groups()
    la = "a" if lt == "t" else "b"
    ra = "a" if rt == "t" else "b"
    return f"{la}.{lcol} {_OP_SQL.get(op, op)} {ra}.{rcol}"


def dc_predicate_repr(predicates: list[str]) -> str:
    """Return the denial constraint in logical form and as a SQL NOT EXISTS check."""
    denial = "¬(" + " ∧ ".join(predicates) + ")"
    sql_conj = " AND ".join(_atom_to_sql(p) for p in predicates)
    return f"{denial} :: NOT EXISTS (SELECT 1 FROM t a, t b WHERE {sql_conj})"


def _atom_to_english(atom: str, router: ColumnTypeRouter) -> str:
    m = _ATOM_RE.match(atom)
    if not m:
        return atom  # unmappable: literal fallback (never an empty description)
    _, lcol, op, _, rcol = m.groups()
    type_of = {c.name: c.type_class for c in router.columns()}
    words = _OP_WORDS_DATETIME if type_of.get(lcol) == "datetime" else _OP_WORDS_NUMERIC
    return f"one record's {humanize(lcol)} {words.get(op, op)} another's {humanize(rcol)}"


def _sentence(text: str) -> str:
    """Capitalise the first character without touching the rest.

    Column names are humanised to lowercase, so templates that start with one need this.
    """
    return text[:1].upper() + text[1:] if text else text


def nl_description(rule: Level1Rule, router: ColumnTypeRouter) -> str:
    """Return a one-sentence plain-language description of a Level 1 rule."""
    return _sentence(_nl_body(rule, router))


def _nl_body(rule: Level1Rule, router: ColumnTypeRouter) -> str:
    lhs = [humanize(c) for c in rule.lhs]
    rhs = humanize(rule.rhs) if rule.rhs else ""
    fam = rule.family

    if fam == "FD":
        return f"Each combination of {_join(lhs)} determines a single {rhs}."
    if fam == "AFD":
        return f"{_join(lhs)} almost always determines {rhs} (holds for {rule.support_rate:.1%} of rows)."
    if fam == "PFD":
        return (
            f"Within most categories, {_join(lhs)} determines {rhs}; exceptions "
            f"are spread evenly across {rule.n_groups} groups "
            f"(per-value consistency {rule.metric_value:.1%})."
        )
    if fam == "DC":
        phrases = [_atom_to_english(p, router) for p in rule.predicates]
        return "No two records may have " + _join(phrases) + "."
    if fam == "CFD":
        col = humanize(rule.condition.column) if rule.condition else ""
        val = rule.condition.value if rule.condition else ""
        return f"When {col} = {val}, {_join(lhs)} determines {rhs} exactly."
    return ""  # unreachable for the five families


def fill_dual_representation(rule: Level1Rule, router: ColumnTypeRouter) -> Level1Rule:
    """Populate ``predicate_repr`` and ``nl_description`` in place; return rule."""
    if rule.family == "DC":
        rule.predicate_repr = dc_predicate_repr(rule.predicates)
    elif rule.family == "PFD":
        rule.predicate_repr = pfd_predicate_repr(rule.lhs, rule.rhs, rule.metric_value)  # pyright: ignore[reportArgumentType]
    elif rule.family == "CFD" and rule.condition is not None:
        rule.predicate_repr = cfd_predicate_repr(rule.lhs, rule.rhs, rule.condition.column, rule.condition.value)  # pyright: ignore[reportArgumentType]
    else:  # FD, AFD
        rule.predicate_repr = fd_predicate_repr(rule.lhs, rule.rhs)  # pyright: ignore[reportArgumentType]
    rule.nl_description = nl_description(rule, router)
    if rule.bijection_note:
        rule.nl_description += f" {rule.bijection_note}."
    return rule
