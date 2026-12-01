# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Pipeline outputs → the analytics the review screens show.

Two readings of the same run:

* **Symbolic** (stages 1 to 4): what deterministic profiling and dependency mining
  found — column statistics, data-health detectors, column roles, mined
  dependencies with their support, and the L0 rule catalogue.
* **Neuro** (stage 5, L2): what the assistant did with those signals — the inferred
  domain, the context budget it was given, how far its repeated drafts agreed at
  each of the eight steps, and the scores that order the review queue.

Note the boundary: L1 dependency mining lives in stage 1 and is *symbolic* — it is
Desbordante algorithms over the table, not a model. The neuro part is stage 5 alone.

Every number here is read from an artefact. Nothing is estimated, and a section
whose artefact is absent reports that rather than rendering an empty chart.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from verity_web import charts, config
from verity_web.adapters import LANE_LABEL
from verity_web.repo import read_json

if TYPE_CHECKING:
    from pathlib import Path

#: Profiling-pack relationship keys that hold mined dependencies, in display order.
_DEPENDENCY_FAMILIES = (
    "functional_dependencies",
    "probabilistic_dependencies",
    "denial_constraints",
    "conditional_dependencies",
    "inclusion_dependencies",
    "candidate_foreign_keys",
)

_FAMILY_TITLE = {
    "functional_dependencies": "Functional dependencies (FD)",
    "probabilistic_dependencies": "Probabilistic dependencies (PFD)",
    "denial_constraints": "Denial constraints (DC)",
    "conditional_dependencies": "Conditional dependencies (CFD)",
    "inclusion_dependencies": "Inclusion dependencies (IND)",
    "candidate_foreign_keys": "Candidate foreign keys",
}


@dataclass
class Section:
    """One block on an analytics screen."""

    title: str
    #: One sentence saying what the reader is looking at.
    lede: str = ""
    svg: str = ""
    rows: list[dict] = field(default_factory=list)
    tiles: list[dict] = field(default_factory=list)
    caution: str = ""
    #: Shown instead of everything else when the artefact is missing.
    missing: str = ""
    artefact: str = ""


def _run_dir(run_id: str) -> Path:
    return config.RUNS_ROOT / run_id


def _first_table(pack: dict) -> tuple[str, dict]:
    tables = pack.get("tables") or {}
    for table_id, data in tables.items():
        return str(table_id), data
    return "", {}


def _pct(value: object, digits: int = 2) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value * 100:.{digits}f}%".rstrip("0").rstrip(".") if value else "0%"


def _num(value: object) -> str:
    if isinstance(value, float):
        return f"{value:,.4g}"
    if isinstance(value, int):
        return f"{value:,}"
    return "—" if value is None else str(value)


def _one_line(value: object) -> str:
    return " ".join(str(value or "").split()) or "—"


def _mapping_summary(mapping: dict) -> str:
    parts = []
    for key, value in sorted((mapping or {}).items()):
        if isinstance(value, (int, float, str, bool)):
            parts.append(f"{key}={_num(value)}")
        elif isinstance(value, dict):
            parts.append(
                f"{key}: "
                + ", ".join(
                    f"{sub_key}={_num(sub_value)}"
                    for sub_key, sub_value in sorted(value.items())
                    if isinstance(sub_value, (int, float, str, bool))
                )
            )
    return "; ".join(p for p in parts if p) or "—"


def _flagged_row_samples(
    run_dir: Path, table_id: str, row_ids: list[int], column: str
) -> tuple[list[str], list[dict], bool]:
    if not table_id or not row_ids:
        return [], [], False
    table_path = run_dir / "00_tables" / f"{table_id}.parquet"
    if not table_path.exists():
        return [], [], False
    try:
        import pandas as pd
    except ImportError:
        return [], [], False
    try:
        frame = pd.read_parquet(table_path)
    except Exception:
        return [], [], False

    headers = [str(name) for name in frame.columns]
    rows = []
    limit = 12
    for raw_row_id in row_ids[:limit]:
        try:
            row_id = int(raw_row_id)
        except (TypeError, ValueError):
            continue
        if row_id < 0 or row_id >= len(frame.index):
            continue
        record = frame.iloc[row_id]
        cells = []
        for name, value in record.items():
            text = "" if pd.isna(value) else str(value)
            cells.append(
                {
                    "column": str(name),
                    "value": text,
                    "highlight": str(name) == column,
                }
            )
        rows.append({"row_id": _num(row_id), "cells": cells})
    return headers, rows, len(row_ids) > limit


def _table_doc(doc: dict, table_id: str) -> dict:
    tables = doc.get("tables") or {}
    if isinstance(tables, dict) and table_id and table_id in tables:
        found = tables.get(table_id)
        return found if isinstance(found, dict) else {}
    _, found = _first_table(doc)
    return found if isinstance(found, dict) else {}


def _has_column_ref(text: str, column: str) -> bool:
    return bool(column) and column in str(text or "")


def _relationship_groups(relationships: dict, column: str) -> list[dict]:
    groups: list[dict] = []

    candidate_fks = [
        {
            "relationship": f"{r.get('from_table', '')}.{r.get('from_col', '')} → {r.get('to_table', '')}.{r.get('to_col', '')}",  # noqa: E501
            "column_part": "source" if str(r.get("from_col") or "") == column else "target",
            "containment": _num(r.get("containment_score")),
            "name_similarity": _num(r.get("name_similarity")),
            "combined": _num(r.get("combined_score")),
            "ind_confirmed": "yes" if r.get("ind_confirmed") else "no",
        }
        for r in (relationships.get("candidate_foreign_keys") or [])
        if str(r.get("from_col") or "") == column or str(r.get("to_col") or "") == column
    ]
    if candidate_fks:
        groups.append(
            {
                "title": "Candidate foreign keys",
                "summary": "Cross-table containment and name matches that may license referential rules.",
                "headers": [
                    {"key": "relationship", "label": "Relationship"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "containment", "label": "Containment"},
                    {"key": "name_similarity", "label": "Name sim."},
                    {"key": "combined", "label": "Combined"},
                    {"key": "ind_confirmed", "label": "IND confirmed"},
                ],
                "rows": candidate_fks,
            }
        )

    fds = []
    for r in relationships.get("functional_dependencies") or []:
        lhs = [str(c) for c in (r.get("lhs") or [])]
        rhs = str(r.get("rhs") or "")
        if column not in lhs and column != rhs:
            continue
        fds.append(
            {
                "statement": f"{' + '.join(lhs) or '∅'} → {rhs}",
                "column_part": "determines" if column in lhs else "determined by",
                "support": _num(r.get("support_rate")),
                "conflicting": _num(r.get("conflicting_groups")),
                "groups": _num(r.get("n_groups")),
                "algorithm": str(r.get("algorithm") or "tane_lite"),
                "metric": str(r.get("metric") or "—"),
                "tag": str(r.get("tag") or ""),
            }
        )
    if fds:
        groups.append(
            {
                "title": "Functional dependencies",
                "summary": "Deterministic or approximate mappings that survived the Level 1 filters.",
                "headers": [
                    {"key": "statement", "label": "Dependency"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "support", "label": "Support"},
                    {"key": "conflicting", "label": "Conflicting"},
                    {"key": "groups", "label": "Groups"},
                    {"key": "algorithm", "label": "Algorithm"},
                    {"key": "metric", "label": "Metric"},
                    {"key": "tag", "label": "Tag"},
                ],
                "rows": fds,
            }
        )

    numeric = [
        {
            "other_column": str(r.get("col_b") if str(r.get("col_a") or "") == column else r.get("col_a") or ""),
            "pearson": _num(r.get("pearson")),
            "spearman": _num(r.get("spearman")),
            "n": _num(r.get("n")),
        }
        for r in (relationships.get("numeric_associations") or [])
        if str(r.get("col_a") or "") == column or str(r.get("col_b") or "") == column
    ]
    if numeric:
        groups.append(
            {
                "title": "Numeric associations",
                "summary": "Correlated numeric columns involving this column.",
                "headers": [
                    {"key": "other_column", "label": "Other column"},
                    {"key": "pearson", "label": "Pearson"},
                    {"key": "spearman", "label": "Spearman"},
                    {"key": "n", "label": "n"},
                ],
                "rows": numeric,
            }
        )

    categorical = [
        {
            "other_column": str(r.get("col_b") if str(r.get("col_a") or "") == column else r.get("col_a") or ""),
            "cramers_v": _num(r.get("cramers_v")),
            "chi2_p_value": _num(r.get("chi2_p_value")),
            "n": _num(r.get("n")),
        }
        for r in (relationships.get("categorical_associations") or [])
        if str(r.get("col_a") or "") == column or str(r.get("col_b") or "") == column
    ]
    if categorical:
        groups.append(
            {
                "title": "Categorical associations",
                "summary": "Cramér's V associations involving this column.",
                "headers": [
                    {"key": "other_column", "label": "Other column"},
                    {"key": "cramers_v", "label": "Cramér's V"},
                    {"key": "chi2_p_value", "label": "chi² p"},
                    {"key": "n", "label": "n"},
                ],
                "rows": categorical,
            }
        )

    linear = []
    for r in relationships.get("linear_combinations") or []:
        target = str(r.get("target") or "")
        sources = [str(s) for s in (r.get("sources") or [])]
        if column != target and column not in sources:
            continue
        coeffs = [f"{float(c):+.4g}×{s}" for c, s in zip(r.get("coefficients") or [], sources)]
        formula = " ".join(coeffs) + (f" {float(r.get('intercept') or 0):+.4g}" if coeffs else "")
        linear.append(
            {
                "target": target,
                "column_part": "derived target" if column == target else "source",
                "sources": ", ".join(sources),
                "formula": formula or "—",
                "r_squared": _num(r.get("r_squared")),
            }
        )
    if linear:
        groups.append(
            {
                "title": "Linear combinations",
                "summary": "Derived numeric relationships and source columns involving this column.",
                "headers": [
                    {"key": "target", "label": "Target"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "sources", "label": "Sources"},
                    {"key": "formula", "label": "Formula"},
                    {"key": "r_squared", "label": "R²"},
                ],
                "rows": linear,
            }
        )

    ordering = [
        {
            "pair": f"{r.get('col_a', '')} ↔ {r.get('col_b', '')}",
            "column_part": "first" if str(r.get("col_a") or "") == column else "second",
            "support": _num(r.get("support_rate")),
            "direction": str(r.get("direction") or "—"),
        }
        for r in (relationships.get("ordering_pairs") or [])
        if str(r.get("col_a") or "") == column or str(r.get("col_b") or "") == column
    ]
    if ordering:
        groups.append(
            {
                "title": "Ordering pairs",
                "summary": "Temporal or ordinal pair relationships involving this column.",
                "headers": [
                    {"key": "pair", "label": "Pair"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "support", "label": "Support"},
                    {"key": "direction", "label": "Direction"},
                ],
                "rows": ordering,
            }
        )

    inds = [
        {
            "statement": f"{r.get('from_col', '')} ⊆ {r.get('to_table', '')}.{r.get('to_col', '')}",
            "column_part": "source" if str(r.get("from_col") or "") == column else "target",
            "coverage": _num(r.get("coverage")),
            "distinct": _num(r.get("n_distinct")),
            "exact": "yes" if r.get("exact") else "no",
        }
        for r in (relationships.get("inclusion_dependencies") or [])
        if str(r.get("from_col") or "") == column or str(r.get("to_col") or "") == column
    ]
    if inds:
        groups.append(
            {
                "title": "Inclusion dependencies",
                "summary": "Cross-table containment rules involving this column.",
                "headers": [
                    {"key": "statement", "label": "Dependency"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "coverage", "label": "Coverage"},
                    {"key": "distinct", "label": "Distinct"},
                    {"key": "exact", "label": "Exact"},
                ],
                "rows": inds,
            }
        )

    pfds = []
    for r in relationships.get("probabilistic_dependencies") or []:
        lhs = [str(c) for c in (r.get("lhs") or [])]
        rhs = str(r.get("rhs") or "")
        if column not in lhs and column != rhs:
            continue
        pfds.append(
            {
                "statement": f"{' + '.join(lhs) or '∅'} → {rhs}",
                "column_part": "determines" if column in lhs else "determined by",
                "per_value": _num(r.get("metric_value")),
                "groups": _num(r.get("n_groups")),
            }
        )
    if pfds:
        groups.append(
            {
                "title": "Probabilistic dependencies",
                "summary": "Per-category dependencies involving this column.",
                "headers": [
                    {"key": "statement", "label": "Dependency"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "per_value", "label": "Per-value"},
                    {"key": "groups", "label": "Groups"},
                ],
                "rows": pfds,
            }
        )

    dcs = [
        {
            "description": str(r.get("nl_description") or "—"),
            "support": _num(r.get("support_rate")),
            "g1": _num(r.get("metric_value")),
            "predicate": str(r.get("predicate_repr") or "—"),
        }
        for r in (relationships.get("denial_constraints") or [])
        if _has_column_ref(r.get("nl_description"), column)
        or _has_column_ref(r.get("predicate_repr"), column)
        or any(_has_column_ref(p, column) for p in (r.get("predicates") or []))
    ]
    if dcs:
        groups.append(
            {
                "title": "Denial constraints",
                "summary": "Cross-row constraints whose predicates mention this column.",
                "headers": [
                    {"key": "description", "label": "Description"},
                    {"key": "support", "label": "Support"},
                    {"key": "g1", "label": "g1"},
                    {"key": "predicate", "label": "Predicate"},
                ],
                "rows": dcs,
            }
        )

    cfds = []
    for r in relationships.get("conditional_dependencies") or []:
        lhs = [str(c) for c in (r.get("lhs") or [])]
        rhs = str(r.get("rhs") or "")
        condition = r.get("condition") or {}
        if column not in lhs and column != rhs and str(condition.get("column") or "") != column:
            continue
        cfds.append(
            {
                "rule": f"{' + '.join(lhs) or '∅'} → {rhs}",
                "column_part": (
                    "slice column"
                    if str(condition.get("column") or "") == column
                    else "determines"
                    if column in lhs
                    else "determined by"
                ),
                "slice": f"{condition.get('column', '—')} = {condition.get('value', '—')}",
                "slice_g1": _num(r.get("metric_value")),
                "groups": _num(r.get("n_groups")),
            }
        )
    if cfds:
        groups.append(
            {
                "title": "Conditional dependencies",
                "summary": "Dependencies that hold only within a named slice involving this column.",
                "headers": [
                    {"key": "rule", "label": "Rule"},
                    {"key": "column_part", "label": f"{column}'s part"},
                    {"key": "slice", "label": "Slice"},
                    {"key": "slice_g1", "label": "Slice g1"},
                    {"key": "groups", "label": "Groups"},
                ],
                "rows": cfds,
            }
        )

    return groups


def symbolic(run_id: str) -> dict:
    """Stage 1 to 4 outputs, as sections."""
    run_dir = _run_dir(run_id)
    pack = read_json(run_dir / "01_profiling_pack.json", default=None)
    issues = read_json(run_dir / "02_pre_existing_issues.json", default=None)
    roles = read_json(run_dir / "03_column_role_manifest.json", default=None)
    l0 = read_json(run_dir / "04_rule_catalog_L0.json", default=None)

    sections: list[Section] = []
    if not isinstance(pack, dict):
        return {
            "sections": [
                Section(
                    title="Schema & profiling",
                    missing="Stage 1 has not produced a profiling pack for this run yet.",
                )
            ],
            "columns": [],
            "table_id": "",
            "tiles": [],
        }

    table_id, table = _first_table(pack)
    structural = (table.get("structural") or {}).get("columns") or {}
    relationships = table.get("relationships") or {}

    n_cols = len(structural)
    rows_total = max((c.get("row_count") or 0) for c in structural.values()) if structural else 0
    nulls = [(name, c.get("null_rate") or 0.0) for name, c in structural.items()]
    worst_null = max(nulls, key=lambda kv: kv[1]) if nulls else ("—", 0.0)
    semantic = Counter(str(c.get("inferred_semantic_type") or "unknown") for c in structural.values())
    pk_candidates = [n for n, c in structural.items() if c.get("is_candidate_pk")]

    tiles = [
        {"label": "Rows profiled", "value": _num(rows_total)},
        {"label": "Columns", "value": _num(n_cols)},
        {
            "label": "Highest null rate",
            "value": _pct(worst_null[1]),
            "note": worst_null[0],
            "adverse": worst_null[1] > 0,
        },
        {"label": "Candidate keys", "value": _num(len(pk_candidates)), "note": ", ".join(pk_candidates[:2]) or "none"},
    ]

    null_rows = [
        charts.Row(name, rate, _pct(rate), adverse=rate > 0) for name, rate in sorted(nulls, key=lambda kv: -kv[1])
    ]
    sections.append(
        Section(
            title="Completeness",
            lede="Null rate per column, measured on this snapshot. A column with any missing "
            "values is marked, because a completeness rule over it can fire.",
            svg=charts.bars(null_rows, max_value=max([r for _, r in nulls] + [0.0001]), caption="null rate per column"),
            caution="A null rate of zero here does not establish that the column can never be null.",
            artefact="01_profiling_pack.json · structural",
        )
    )

    distinct_rows = [
        charts.Row(
            name,
            c.get("distinct_count") or 0,
            _num(c.get("distinct_count")),
            note=str(c.get("cardinality_class") or ""),
        )
        for name, c in sorted(structural.items(), key=lambda kv: -(kv[1].get("distinct_count") or 0))
    ]
    sections.append(
        Section(
            title="Cardinality",
            lede="Distinct values per column. This is what uniqueness and domain-membership candidates are mined from.",
            svg=charts.bars(distinct_rows, caption="distinct values per column"),
            artefact="01_profiling_pack.json · structural",
        )
    )

    sections.append(
        Section(
            title="Inferred semantic types",
            lede="How stage 1 classified each column. The type decides which rule families stage 4 will even consider.",
            svg=charts.bars(
                [charts.Row(kind.replace("_", " "), count, _num(count)) for kind, count in semantic.most_common()],
                caption="columns per semantic type",
            ),
            artefact="01_profiling_pack.json · structural",
        )
    )

    if isinstance(issues, dict):
        _, health = _first_table(issues)
        breakdown = health.get("detector_breakdown") or {}
        agreement = health.get("detector_agreement_distribution") or {}
        flagged = {
            name: len((entry or {}).get("row_ids") or []) for name, entry in (health.get("cells_flagged") or {}).items()
        }
        # Only cells enough detectors agreed on are masked, so a large flag count
        # with a small masked count is the ensemble disagreeing, not a data disaster.
        detector_rows = [
            charts.Row(
                str(name).replace("_", " "),
                int((d or {}).get("flag_count") or 0),
                _num((d or {}).get("flag_count")),
                note=f"{_num((d or {}).get('high_confidence_count'))} high-confidence",
            )
            for name, d in sorted(breakdown.items(), key=lambda kv: -((kv[1] or {}).get("flag_count") or 0))
        ]
        sections.append(
            Section(
                title="Data health",
                lede="What each detector flagged, before any rule was written. A cell is masked only "
                "when enough detectors agree, so a large flag count beside a small masked count "
                "is the ensemble disagreeing — not a broken table.",
                tiles=[
                    {
                        "label": "Masked cells",
                        "value": _num(health.get("masked_cell_count")),
                        "note": _pct(health.get("masked_cell_rate"), 4),
                        "adverse": bool(health.get("masked_cell_count")),
                    },
                    {
                        "label": "Masked rows",
                        "value": _num(health.get("masked_row_count")),
                        "note": _pct(health.get("masked_row_rate"), 4),
                    },
                    {
                        "label": "Quality warning",
                        "value": "yes" if health.get("dataset_quality_warning") else "no",
                        "note": str(health.get("dataset_quality_warning_reason") or "no reason recorded"),
                        "adverse": bool(health.get("dataset_quality_warning")),
                    },
                ],
                svg=charts.bars(detector_rows, caption="cells flagged per detector"),
                rows=[
                    {"key": f"flagged cells · {name}", "value": _num(count)}
                    for name, count in sorted(flagged.items(), key=lambda kv: -kv[1])
                    if count
                ]
                + [
                    {"key": f"cells with {str(k).replace('votes_', '')} detector vote(s)", "value": _num(v)}
                    for k, v in sorted(agreement.items())
                    if v
                ],
                caution="Masking keeps a mined rule from being fitted to a pre-existing defect. It "
                "does not repair the data, and an unmasked cell is not certified correct.",
                artefact="02_pre_existing_issues.json",
            )
        )
    else:
        sections.append(Section(title="Data health", missing="Stage 2 has not run for this run yet."))

    if isinstance(roles, dict):
        by_role = (roles.get("coverage_summary") or {}).get("by_role") or {}
        role_rows = [
            charts.Row(
                name.replace("_", " ").title(),
                int((d or {}).get("column_count") or 0),
                _num((d or {}).get("column_count")),
                note=f"{(d or {}).get('static_applicable_error_count', 0)} applicable rule types",
            )
            for name, d in sorted(by_role.items(), key=lambda kv: -((kv[1] or {}).get("column_count") or 0))
            if (d or {}).get("column_count")
        ]
        sections.append(
            Section(
                title="Column roles",
                lede="Each column's role decides which rule types apply to it. Roles with no columns are omitted.",
                svg=charts.bars(role_rows, caption="columns per role"),
                artefact="03_column_role_manifest.json",
            )
        )
    else:
        sections.append(Section(title="Column roles", missing="Stage 3 has not run for this run yet."))

    family_rows, dependency_detail = [], []
    for key in _DEPENDENCY_FAMILIES:
        found = relationships.get(key) or []
        if not isinstance(found, list):
            continue
        family_rows.append(charts.Row(_FAMILY_TITLE.get(key, key), len(found), _num(len(found)), executable=True))
        for record in found[:6]:
            lhs = " + ".join(str(c) for c in (record.get("lhs") or []))
            rhs = str(record.get("rhs") or "")
            if key == "candidate_foreign_keys":
                statement = (
                    f"{record.get('from_table', '')}.{record.get('from_col', '')} → "
                    f"{record.get('to_table', '')}.{record.get('to_col', '')}"
                )
            elif key == "inclusion_dependencies":
                statement = f"{record.get('from_col', '')} ⊆ {record.get('to_table', '')}.{record.get('to_col', '')}"
            elif key == "conditional_dependencies":
                condition = record.get("condition") or {}
                statement = f"{lhs or '∅'} → {rhs} WHERE {condition.get('column', '—')} = {condition.get('value', '—')}"
            elif key == "denial_constraints":
                statement = str(record.get("nl_description") or record.get("predicate_repr") or "—")
            else:
                statement = f"{lhs or '∅'} → {rhs}" if rhs else str(record.get("predicate") or "—")
            conflicting = record.get("conflicting_groups")
            dependency_detail.append(
                {
                    "family": _FAMILY_TITLE.get(key, key).split(" (")[0],
                    "statement": statement,
                    "support": record.get("support_rate"),
                    "support_text": _num(record.get("support_rate")),
                    "groups": _num(record.get("n_groups")),
                    "conflicting": conflicting,
                    "conflicting_text": _num(conflicting),
                    "algorithm": ", ".join(record.get("sources") or []) or str(record.get("algorithm") or "—"),
                    "tag": str(record.get("tag") or ""),
                }
            )

    sections.append(
        Section(
            title="Mined dependencies (L1)",
            lede="Dependencies found by the mining algorithms over the table itself. This is the "
            "symbolic half of the pipeline: no model was involved, and support is measured, "
            "not judged.",
            svg=charts.bars(family_rows, caption="mined dependencies per family"),
            caution="Support measures how often a pattern holds in this snapshot, not whether it is "
            "a constraint. A dependency can hold perfectly and still be a coincidence.",
            artefact="01_profiling_pack.json · relationships",
        )
    )

    associations = (relationships.get("categorical_associations") or []) + (
        relationships.get("numeric_associations") or []
    )
    if associations:
        sections.append(
            Section(
                title="Column associations",
                lede="Pairs that move together. An association is not a dependency — it is a reason "
                "to look, and the reason several candidates exist at all.",
                svg=charts.bars(
                    [
                        charts.Row(
                            (
                                f"{a.get('lhs') or a.get('a') or a.get('col_a') or '?'} × "
                                f"{a.get('rhs') or a.get('b') or a.get('col_b') or '?'}"
                            ),
                            float(a.get("cramers_v") or a.get("value") or a.get("pearson") or 0.0),
                            _num(a.get("cramers_v") or a.get("value") or a.get("pearson")),
                            note=str(a.get("metric") or "association"),
                        )
                        for a in associations
                    ],
                    caption="association strength per column pair",
                ),
                artefact="01_profiling_pack.json · relationships",
            )
        )

    if isinstance(l0, dict):
        families = l0.get("family_counts") or Counter(str(r.get("rule_family")) for r in (l0.get("rules") or []))
        confidence = l0.get("confidence_summary") or {}
        sections.append(
            Section(
                title="Foundational rules (L0)",
                lede="Rules synthesised deterministically from the profile and the roles. Every one "
                "is executable, and every one is a candidate the reviewer can still reject.",
                tiles=[{"label": "L0 rules", "value": _num(len(l0.get("rules") or []))}]
                + [
                    {"label": k.replace("_", " "), "value": _num(v)}
                    for k, v in list(confidence.items())[:3]
                    if isinstance(v, (int, float))
                ],
                svg=charts.bars(
                    [
                        charts.Row(str(name), int(count or 0), _num(count), executable=True)
                        for name, count in sorted(dict(families).items(), key=lambda kv: -(kv[1] or 0))
                        if count
                    ],
                    caption="L0 rules per family",
                ),
                artefact="04_rule_catalog_L0.json",
            )
        )
    else:
        sections.append(Section(title="Foundational rules (L0)", missing="Stage 4 has not run for this run yet."))

    return {
        "sections": sections,
        "tiles": tiles,
        "columns": sorted(structural.keys()),
        "table_id": table_id,
        "dependency_detail": dependency_detail,
    }


def neuro(run_id: str) -> dict:
    """Stage 5 outputs — what the assistant did, and how far it agreed with itself."""
    run_dir = _run_dir(run_id)
    meta = read_json(run_dir / "07_l2_meta.json", default=None)
    review = read_json(run_dir / "07_l2_human_review.json", default=None)
    bundles_doc = read_json(run_dir / "07_l2_context_bundles.json", default=None)

    if not isinstance(meta, dict):
        return {
            "sections": [
                Section(
                    title="Contextual rule mining",
                    missing="Stage 5 has not run for this run yet, so there is nothing for the assistant to have done.",
                )
            ],
            "tiles": [],
        }

    entries = (review or {}).get("rules") or []
    runs_per = meta.get("runs_per_bundle") or {}
    sections: list[Section] = []

    tiles = [
        {
            "label": "Inferred domain",
            "value": str(meta.get("domain_inferred") or "unknown"),
            "note": f"confidence {_num(meta.get('domain_confidence'))}",
        },
        {"label": "Candidates produced", "value": _num(len(entries))},
        {
            "label": "Drafts per candidate",
            "value": _num(runs_per.get("median") or runs_per.get("min")),
            "note": f"min {_num(runs_per.get('min'))} · max {_num(runs_per.get('max'))}",
        },
        {
            "label": "Draft parse failures",
            "value": _pct(meta.get("parse_failure_rate"), 2),
            "adverse": bool(meta.get("parse_failure_rate")),
            "note": "drafts the parser could not read",
        },
    ]

    if entries:
        from verity_web import adapters

        per_step: dict[int, list[float]] = {i: [] for i in range(1, 9)}
        for entry in entries:
            for key, value in (entry.get("agreement_by_step") or {}).items():
                try:
                    step = int(key)
                except (TypeError, ValueError):
                    continue
                if step in per_step and isinstance(value, (int, float)):
                    per_step[step].append(float(value))
        means = [(sum(v) / len(v)) if v else 0.0 for step, v in sorted(per_step.items())]
        labels: list[str] = list(adapters.STEP_LABELS)
        weakest = min(range(8), key=lambda i: means[i]) if any(means) else 0
        sections.append(
            Section(
                title="Where the drafts diverged",
                lede="Mean agreement across the repeated drafts at each of the eight audit steps, "
                "over every candidate in the run. This is a property of the assistant's "
                "behaviour, not of the rules.",
                svg=charts.columns(
                    means,
                    labels,
                    width=660,
                    height=132,
                    adverse=[i == weakest for i in range(8)],
                    caption="mean draft agreement per audit step",
                ),
                rows=[{"key": f"step {i + 1} · {labels[i].lower()}", "value": _num(means[i])} for i in range(8)],
                caution="Agreement is a count of drafts that reached the same conclusion. It is not "
                "a probability that any rule is correct — the drafts can agree and still be "
                "wrong together.",
                artefact="07_l2_human_review.json · agreement_by_step",
            )
        )

        lanes = Counter(str(e.get("lane") or "") for e in entries)
        validity = Counter(str(e.get("validity") or "") for e in entries)
        vacuity = Counter(str(e.get("vacuity") or "") for e in entries)
        utility = Counter(str(e.get("utility") or "") for e in entries)
        sections.append(
            Section(
                title="How candidates were routed",
                lede="The lane each candidate landed in, and the three judgements that decide it. "
                "Lanes are defaults, never verdicts — the reviewer overrides them.",
                svg=charts.bars(
                    [
                        charts.Row(LANE_LABEL["CONFIRMED"], lanes.get("CONFIRMED", 0), _num(lanes.get("CONFIRMED", 0))),
                        charts.Row(
                            LANE_LABEL["NEEDS_JUDGMENT"],
                            lanes.get("NEEDS_JUDGMENT", 0),
                            _num(lanes.get("NEEDS_JUDGMENT", 0)),
                            adverse=True,
                            note="where reviewer effort pays off",
                        ),
                        charts.Row(
                            LANE_LABEL["SUPPRESSED"],
                            lanes.get("SUPPRESSED", 0),
                            _num(lanes.get("SUPPRESSED", 0)),
                            note="kept, never deleted",
                        ),
                    ],
                    caption="candidates per lane",
                ),
                rows=[{"key": f"validity · {k or 'unset'}", "value": _num(v)} for k, v in sorted(validity.items())]
                + [{"key": f"utility · {k or 'unset'}", "value": _num(v)} for k, v in sorted(utility.items())]
                + [{"key": f"vacuity · {k or 'unset'}", "value": _num(v)} for k, v in sorted(vacuity.items())],
                artefact="07_l2_human_review.json",
            )
        )

        def histogram(values: list[float], bins: int = 10) -> tuple[list[float], list[str]]:
            counts = [0.0] * bins
            for value in values:
                index = min(bins - 1, max(0, int(float(value) * bins)))
                counts[index] += 1
            return counts, [f"{i / bins:.1f}" for i in range(bins)]

        conf = [float(e.get("confidence_score") or 0.0) for e in entries]
        inter = [float(e.get("interestingness_score") or 0.0) for e in entries]
        conf_counts, conf_labels = histogram(conf)
        inter_counts, inter_labels = histogram(inter)
        sections.append(
            Section(
                title="Assistive scores",
                lede="The two signals that order the review queue. They are ranking features: "
                "self-consistency across drafts, and how non-obvious a candidate is.",
                svg=charts.columns(
                    conf_counts, conf_labels, width=660, height=118, caption="candidates by self-consistency score"
                )
                + '<div class="meta" style="margin:4px 0 14px">self-consistency across drafts</div>'
                + charts.columns(
                    inter_counts, inter_labels, width=660, height=118, caption="candidates by interestingness score"
                )
                + '<div class="meta" style="margin:4px 0 0">interestingness</div>',
                rows=[
                    {"key": "self-consistency · median", "value": _num(sorted(conf)[len(conf) // 2] if conf else None)},
                    {
                        "key": "interestingness · median",
                        "value": _num(sorted(inter)[len(inter) // 2] if inter else None),
                    },
                ],
                caution="These order the queue. Neither is a calibrated probability that a rule is "
                "valid, and the interface never displays them as one.",
                artefact="07_l2_human_review.json · scores",
            )
        )

    families = meta.get("family_counts") or {}
    types = meta.get("type_counts") or {}
    severity = meta.get("severity_counts") or {}
    sections.append(
        Section(
            title="What was produced",
            lede="Candidates by signal family, by rule type, and by the severity the engine would enforce them at.",
            svg=charts.bars(
                [
                    charts.Row(str(k), int(v or 0), _num(v), executable=True)
                    for k, v in sorted(families.items(), key=lambda kv: -(kv[1] or 0))
                    if v
                ],
                caption="candidates per family",
            ),
            rows=[{"key": f"type · {k}", "value": _num(v)} for k, v in types.items()]
            + [{"key": f"severity · {k}", "value": _num(v)} for k, v in severity.items()],
            artefact="07_l2_meta.json",
        )
    )

    if isinstance(bundles_doc, dict):
        bundles = bundles_doc.get("bundles") or []
        tokens = [int(b.get("token_estimate") or 0) for b in bundles]
        trims = Counter(reason.split(":")[0] for b in bundles for reason in (b.get("trimmed") or []))
        n_trimmed = sum(1 for b in bundles if b.get("trimmed"))
        buckets = [0.0] * 10
        if tokens:
            top = max(tokens) or 1
            for value in tokens:
                buckets[min(9, int(value / top * 10))] += 1
        sections.append(
            Section(
                title="Context the assistant was given",
                lede="Each candidate was audited from a packed bundle of profile statistics, mined "
                "support, and sampled rows. Bundles over budget were trimmed, and what was "
                "dropped is recorded.",
                tiles=[
                    {"label": "Bundles", "value": _num(len(bundles))},
                    {"label": "Median tokens", "value": _num(sorted(tokens)[len(tokens) // 2] if tokens else None)},
                    {
                        "label": "Trimmed to fit",
                        "value": _num(n_trimmed),
                        "adverse": bool(n_trimmed),
                        "note": f"of {len(bundles)} bundles",
                    },
                ],
                svg=charts.columns(
                    buckets,
                    [f"{i * 10}%" for i in range(10)],
                    width=660,
                    height=112,
                    caption="bundles by token estimate, share of the largest",
                ),
                rows=[{"key": f"dropped · {k}", "value": _num(v)} for k, v in trims.most_common()],
                caution="A trimmed bundle means the assistant judged that candidate on less evidence "
                "than a full one. The inspection surface shows exactly what each step saw.",
                artefact="07_l2_context_bundles.json",
            )
        )

    timings = meta.get("timings_s") or {}
    if timings:
        total = sum(float(v or 0) for v in timings.values())
        sections.append(
            Section(
                title="Where the time went",
                lede="Wall-clock seconds per sub-stage of the last stage-5 run.",
                svg=charts.bars(
                    [
                        charts.Row(str(k).replace("_", " "), float(v or 0), f"{float(v or 0):,.1f}s")
                        for k, v in sorted(timings.items(), key=lambda kv: -float(kv[1] or 0))
                    ],
                    caption="seconds per sub-stage",
                ),
                tiles=[
                    {"label": "Total", "value": f"{total:,.0f}s"},
                    {
                        "label": "Signals in",
                        "value": _num(meta.get("n_signals_in")),
                        "note": f"{_num(meta.get('n_signals_dropped'))} dropped",
                    },
                ],
                artefact="07_l2_meta.json · timings_s",
            )
        )

    return {"sections": sections, "tiles": tiles}


#: Rows shown in a data snapshot. Enough to see the shape of the table, few enough
#: that it stays a glance rather than a browser.
SNAPSHOT_ROWS = 10


def snapshot(run_id: str, limit: int = SNAPSHOT_ROWS, highlight: list[str] | tuple[str, ...] = ()) -> dict:
    """The first *limit* rows of the run's table, as uploaded.

    Every other screen shows what the pipeline *derived*; this one shows what it
    read. Columns in *highlight* are marked, so a rule's own columns stand out
    among thirty others.

    Read through DuckDB with a LIMIT rather than pandas, so a wide or long table
    costs the same as a narrow one — the snapshot must never load the table.
    """
    run_dir = _run_dir(run_id)
    pack = read_json(run_dir / "01_profiling_pack.json", default={}) or {}
    table_id, _ = _first_table(pack)
    path = run_dir / "00_tables" / f"{table_id}.parquet"
    empty = {
        "table_id": table_id,
        "headers": [],
        "rows": [],
        "n_rows": 0,
        "limit": limit,
        "highlight": list(highlight),
        "missing": True,
    }
    if not table_id or not path.exists():
        return empty

    try:
        import duckdb
    except ImportError:
        return empty
    try:
        conn = duckdb.connect(":memory:")
        conn.execute("SET threads=1")
        src = f"read_parquet('{path.as_posix()}')"
        n_rows = int(conn.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0])  # pyright: ignore[reportOptionalSubscript]
        frame = conn.execute(f"SELECT * FROM {src} LIMIT {int(limit)}").fetchdf()
        conn.close()
    except Exception:
        return empty

    wanted = {str(c) for c in highlight}
    headers = [str(c) for c in frame.columns]
    rows = []
    for position, (_, record) in enumerate(frame.iterrows()):
        rows.append(
            {
                "row_id": _num(position),
                "cells": [
                    {
                        "column": str(name),
                        # A null is a fact about the data, so it is shown as one rather
                        # than as an empty cell that reads like a rendering gap.
                        "value": "—" if _is_null(value) else _one_line(value),
                        "null": _is_null(value),
                        "highlight": str(name) in wanted,
                    }
                    for name, value in record.items()
                ],
            }
        )
    return {
        "table_id": table_id,
        "headers": headers,
        "rows": rows,
        "n_rows": n_rows,
        "limit": limit,
        "highlight": sorted(wanted & set(headers)),
        "missing": False,
    }


def _is_null(value: object) -> bool:
    try:
        import pandas as pd

        return bool(pd.isna(value))
    except (ImportError, ValueError, TypeError):
        return value is None


def column_dossier(run_id: str, column: str) -> dict:
    """Everything the pipeline recorded about one column, across all stages.

    This is what makes the provenance view answer the reviewer's actual question:
    not "is this score high" but "what does the whole pipeline know about the column
    this rule constrains".
    """
    run_dir = _run_dir(run_id)
    pack = read_json(run_dir / "01_profiling_pack.json", default={}) or {}
    issues = read_json(run_dir / "02_pre_existing_issues.json", default={}) or {}
    roles = read_json(run_dir / "03_column_role_manifest.json", default={}) or {}
    l0 = read_json(run_dir / "04_rule_catalog_L0.json", default={}) or {}
    review = read_json(run_dir / "07_l2_human_review.json", default={}) or {}

    table_id, table = _first_table(pack)
    issue_table = _table_doc(issues, table_id)
    role_table = _table_doc(roles, table_id)
    structural = ((table.get("structural") or {}).get("columns") or {}).get(column) or {}
    relationships = table.get("relationships") or {}
    distributional = structural.get("distributional") or {}

    # Stage 1 — statistics
    facts = [
        {"key": "physical type", "value": _num(structural.get("physical_dtype"))},
        {
            "key": "semantic type",
            "value": _num(structural.get("inferred_semantic_type")),
            "note": f"confidence {_num(structural.get('semantic_type_confidence'))}",
        },
        {
            "key": "null rate",
            "value": _pct(structural.get("null_rate"), 4),
            "adverse": bool(structural.get("null_rate")),
        },
        {
            "key": "distinct",
            "value": _num(structural.get("distinct_count")),
            "note": str(structural.get("cardinality_class") or ""),
        },
        {"key": "candidate key", "value": "yes" if structural.get("is_candidate_pk") else "no"},
    ]

    numeric = distributional.get("numeric") or {}
    categorical = distributional.get("categorical") or {}
    spread_svg = charts.percentile_strip(numeric, caption=f"{column} distribution") if numeric else ""
    top_svg = ""
    if categorical.get("top_k"):
        top = categorical["top_k"][:8]
        top_svg = charts.bars(
            [
                charts.Row(
                    str(item.get("value")),
                    float(item.get("rate") or 0.0),
                    _pct(item.get("rate")),
                    note=f"{_num(item.get('count'))} rows",
                )
                for item in top
            ],
            caption=f"{column} most frequent values",
        )

    if numeric:
        for key, label, adverse in (
            ("mean", "mean", False),
            ("std", "std dev", False),
            ("iqr_outliers_3x", "outliers (3×IQR)", True),
            ("zero_rate", "zero rate", False),
            ("negative_rate", "negative rate", False),
        ):
            if numeric.get(key) is not None:
                value = numeric[key]
                facts.append(
                    {
                        "key": label,
                        "value": _pct(value, 4) if key.endswith("_rate") else _num(value),
                        "adverse": bool(adverse and value),
                    }
                )
    if categorical:
        facts.append({"key": "entropy (bits)", "value": _num(categorical.get("entropy_bits"))})
        facts.append({"key": "long tail size", "value": _num(categorical.get("long_tail_size"))})

    # Stage 2 — cells detectors flagged in this column
    flagged_entry = (issue_table.get("cells_flagged") or {}).get(column) or {}
    flagged = len(flagged_entry.get("row_ids") or [])
    flagged_detectors = sorted(
        {name for votes in (flagged_entry.get("per_row_detectors") or {}).values() for name in (votes or [])}
    )
    flagged_rows = []
    per_row_detectors = flagged_entry.get("per_row_detectors") or {}
    per_row_votes = flagged_entry.get("per_row_votes") or {}
    per_row_high_conf = flagged_entry.get("per_row_high_confidence") or {}
    per_row_high_detectors = flagged_entry.get("per_row_high_confidence_detectors") or {}
    for row_id in flagged_entry.get("row_ids") or []:
        key = str(row_id)
        flagged_rows.append(
            {
                "row_id": _num(row_id),
                "detectors": ", ".join(per_row_detectors.get(key) or []) or "—",
                "votes": _num(per_row_votes.get(key)),
                "high_confidence": "yes" if per_row_high_conf.get(key) else "no",
                "high_conf_detectors": ", ".join(per_row_high_detectors.get(key) or []) or "—",
            }
        )

    # Stage 3 — role
    role_entry = (role_table.get("columns") or {}).get(column) or {}
    role_evidence = role_entry.get("role_evidence") or {}
    semantic_type_evidence = structural.get("semantic_type_evidence") or {}
    semantic_type_detail = [
        {"key": "column", "value": column},
        {"key": "semantic type", "value": str(structural.get("inferred_semantic_type") or "unknown")},
        {"key": "confidence", "value": _num(structural.get("semantic_type_confidence"))},
        {"key": "candidate key", "value": "yes" if structural.get("is_candidate_pk") else "no"},
    ]
    semantic_type_detail.extend(
        {
            "key": key.replace("_", " "),
            "value": _mapping_summary(value) if isinstance(value, dict) else _one_line(value),
        }
        for key, value in sorted(semantic_type_evidence.items())
    )

    role_peers = [
        name
        for name, info in sorted((role_table.get("columns") or {}).items())
        if name != column and str((info or {}).get("role") or "") == str(role_entry.get("role") or "")
    ]

    relationship_groups = _relationship_groups(relationships, column)
    flagged_row_headers, flagged_row_samples, flagged_row_samples_truncated = _flagged_row_samples(
        run_dir, table_id, list(flagged_entry.get("row_ids") or []), column
    )

    # Stage 4 — L0 rules over this column
    l0_rules = [
        {
            "rule_id": r.get("rule_id"),
            "family": r.get("rule_family"),
            "type": r.get("rule_type"),
            "predicate": r.get("formal_predicate"),
            "statement": r.get("natural_language"),
            "confidence": _num(r.get("confidence")),
            "scope": ", ".join(str(c) for c in (r.get("columns") or []))
            or ", ".join(p for p in [str(r.get("column") or ""), str(r.get("secondary_column") or "")] if p)
            or "—",
            "evidence_pointer": str((r.get("evidence") or {}).get("profiling_pointer") or "—"),
            "statistic": "; ".join(
                f"{k}={_num(v)}" for k, v in sorted(((r.get("evidence") or {}).get("statistic") or {}).items())
            )
            or "—",
            "subsumed_by": str(r.get("subsumed_by") or ""),
        }
        for r in (l0.get("rules") or [])
        if column in (r.get("columns") or [])
        or str(r.get("column") or "") == column
        or str(r.get("secondary_column") or "") == column
        or column in str(r.get("formal_predicate") or "")
    ]

    # Stage 5/6 — candidates over this column, and where they were routed
    candidates = [
        {
            "rule_id": e.get("rule_id"),
            "lane": e.get("lane"),
            "lane_label": LANE_LABEL.get(str(e.get("lane") or ""), "—"),
            "family": e.get("family"),
            "statement": e.get("natural_language"),
            "validity": e.get("validity"),
            "agreement": e.get("agreement_overall"),
        }
        for e in (review.get("rules") or [])
        if column in (e.get("columns") or [])
    ]
    lanes = Counter(str(c["lane"]) for c in candidates)

    return {
        "column": column,
        "present": bool(structural),
        "facts": facts,
        "spread_svg": spread_svg,
        "top_svg": top_svg,
        "semantic_type_detail": semantic_type_detail,
        "flagged_cells": flagged,
        "flagged_detectors": flagged_detectors,
        "flagged_rows": flagged_rows,
        "flagged_row_headers": flagged_row_headers,
        "flagged_row_samples": flagged_row_samples,
        "flagged_row_samples_truncated": flagged_row_samples_truncated,
        "role": str(role_entry.get("role") or "—"),
        "role_precedence": _num(role_entry.get("role_precedence")),
        "role_eligible_cells": _num(role_entry.get("eligible_cell_count")),
        "role_semantic_type": str(role_evidence.get("semantic_type") or "—"),
        "role_rule_types": list(role_entry.get("applicable_rule_types") or []),
        "role_criteria": list(role_evidence.get("criteria_passed") or []),
        "role_tied_alternatives": list(role_evidence.get("tied_alternatives") or []),
        "role_peers": role_peers,
        "relationship_groups": relationship_groups,
        "l0_rules": l0_rules,
        "candidates": candidates,
        "lane_svg": charts.bars(
            [
                charts.Row(LANE_LABEL["CONFIRMED"], lanes.get("CONFIRMED", 0), _num(lanes.get("CONFIRMED", 0))),
                charts.Row(
                    LANE_LABEL["NEEDS_JUDGMENT"],
                    lanes.get("NEEDS_JUDGMENT", 0),
                    _num(lanes.get("NEEDS_JUDGMENT", 0)),
                    adverse=True,
                ),
                charts.Row(LANE_LABEL["SUPPRESSED"], lanes.get("SUPPRESSED", 0), _num(lanes.get("SUPPRESSED", 0))),
            ],
            width=340,
            caption=f"candidates over {column} per lane",
        )
        if candidates
        else "",
    }
