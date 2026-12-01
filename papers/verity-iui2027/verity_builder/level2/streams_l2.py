# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: regenerate the three context streams."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from verity_builder.core.artifacts import ArtifactConflict, ArtifactRepository
from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.level2.schemas import ARTEFACT_CONTEXT_BUNDLES, Level2Config
from verity_builder.streams.stream1 import _build_column_entry
from verity_builder.streams.stream3 import _infer_entity, _preexisting_issues_summary, _process_notes

_SCHEMA_VERSIONS = {
    "06_stream1.json": "stream1/2.0",
    "06_stream2.json": "stream2/2.0",
    "06_stream3.json": "stream3/2.0",
}

_STREAM_KINDS = {
    "06_stream1.json": "data_only",
    "06_stream2.json": "schema_only",
    "06_stream3.json": "glossary_augmented",
}

# Shared raw-row sample sent to every stream: the first N and last N rows of the
# table (in table order, so any temporal/sequential structure is visible) plus a
# random 2N rows from the middle to surface what else the table may contain.
_SAMPLE_N = 5

_SAMPLE_NOTE = (
    " The sample rows are presented in table order: the first rows and last rows of "
    "the table are included (so if the table is time-ordered you can see its start and "
    "end), along with randomly sampled rows from the middle."
)

_STREAM1_INSTRUCTION = (
    "Below are sample rows from a table. Propose data quality rules that should hold "
    "for this table. You are given no schema, statistics, or documentation — infer "
    "everything from the data." + _SAMPLE_NOTE
)

_STREAM2_INSTRUCTION = (
    "Below are sample rows from a table together with the column schema and per-column "
    "statistics. Propose data quality rules that should hold for this table. You are "
    "given the column schema and per-column statistics, but no relationships between "
    "columns." + _SAMPLE_NOTE
)


def regenerate_streams(
    run_dir: Path,
    llm: Any,
    config: Level2Config,
    l2_catalog: dict,
    *,
    repo: ArtifactRepository | None = None,
) -> None:
    """Overwrite the Stage 6 streams with Level 2 grounded content."""
    run_dir = Path(run_dir)
    docs = {
        "06_stream1.json": build_stream1(run_dir, config),
        "06_stream2.json": build_stream2(run_dir, config),
        "06_stream3.json": build_stream3(run_dir, llm, config, l2_catalog),
    }
    run_id = run_dir.name

    for name, doc in docs.items():
        generated_at = _existing_generated_at(run_dir / name) or _iso_now()
        doc["_meta"]["generated_at"] = generated_at
        raw = json.dumps(doc, indent=2, sort_keys=False)
        (run_dir / name).write_text(raw)
        if repo is not None:
            try:
                repo.put(run_id, "stage_l2", name, raw.encode(), schema_version=_SCHEMA_VERSIONS[name])
            except ArtifactConflict:
                # Re-runnable stage: a regenerated stream may differ (e.g. stream3's
                # LLM card) — update provenance instead of aborting.
                repo.delete_artifact(run_id, "stage_l2", name)
                repo.put(run_id, "stage_l2", name, raw.encode(), schema_version=_SCHEMA_VERSIONS[name])


def build_stream1(run_dir: Path, config: Level2Config) -> dict:
    """Build the leanest stream: raw samples plus an instruction."""
    pack = _load_pack(run_dir)
    tables: dict[str, Any] = {}

    for table_id in sorted(pack.get("tables", {})):
        structural = (pack["tables"][table_id] or {}).get("structural") or {}
        col_profiles = structural.get("columns") or {}
        tables[table_id] = {
            "table_name": table_id,
            "row_count": int(structural.get("row_count", 0)),
            "column_count": int(structural.get("column_count", len(col_profiles))),
            "samples": _head_tail_random_samples(run_dir, table_id, _SAMPLE_N, seed=config.max_signals),
            "instruction": _STREAM1_INSTRUCTION,
        }

    return _base_doc(run_dir, "06_stream1.json", tables)


def build_stream2(run_dir: Path, config: Level2Config) -> dict:
    """Build the schema-only stream: Stream 1 plus L0 per-column profile."""
    pack = _load_pack(run_dir)
    doc = build_stream1(run_dir, config)
    doc["schema_version"] = _SCHEMA_VERSIONS["06_stream2.json"]
    doc["stream_kind"] = _STREAM_KINDS["06_stream2.json"]

    for table_id in sorted(pack.get("tables", {})):
        structural = (pack["tables"][table_id] or {}).get("structural") or {}
        col_profiles = structural.get("columns") or {}
        doc["tables"][table_id]["columns"] = [
            _build_column_entry(col_name, col_data) for col_name, col_data in sorted(col_profiles.items())
        ]
        doc["tables"][table_id]["instruction"] = _STREAM2_INSTRUCTION

    return doc


def build_stream3(run_dir: Path, llm: Any, config: Level2Config, l2_catalog: dict) -> dict:
    """Build the richest stream: Stream 2 plus dataset card and process constraints."""
    pack = _load_pack(run_dir)
    issues_path = run_dir / "02_pre_existing_issues.json"
    doc = build_stream2(run_dir, config)
    doc["schema_version"] = _SCHEMA_VERSIONS["06_stream3.json"]
    doc["stream_kind"] = _STREAM_KINDS["06_stream3.json"]

    # Prefer the (possibly human-corrected) domain + notes recorded in the context
    # bundles' fingerprint over the catalog-derived tag, so a wrong machine-inferred
    # domain never reaches Stream 3 and the reviewer's notes inform the dataset card.
    fingerprint = _load_domain_fingerprint(run_dir)
    human_notes = str(fingerprint.get("human_notes") or "").strip()

    table_summaries: list[dict[str, Any]] = []
    dataset_card_source = "oracle"
    for table_id in sorted(pack.get("tables", {})):
        table_data = pack["tables"][table_id] or {}
        structural = table_data.get("structural") or {}
        relationships = table_data.get("relationships") or {}
        columns = structural.get("columns") or {}
        distinct_values = _distinct_values(run_dir, table_id, columns, config.domain_distinct_max)
        fds = _fd_constraints(relationships)
        fks = _fk_constraints(relationships)
        domain_tag = str(fingerprint.get("domain_tag") or "").strip() or _domain_tag(l2_catalog)

        try:
            card = _llm_dataset_card(
                llm,
                config,
                domain_tag=domain_tag,
                table_id=table_id,
                columns=columns,
                sample_values=distinct_values,
                fds=fds,
                fks=fks,
                human_notes=human_notes,
            )
        except Exception:
            dataset_card_source = "template_fallback"
            card = _template_dataset_card(structural, table_id, columns)

        doc["tables"][table_id]["process_constraints"] = {
            "functional_dependencies": fds,
            "candidate_foreign_keys": fks,
        }
        doc["tables"][table_id]["observed_ranges"] = _observed_ranges(columns)
        doc["tables"][table_id]["null_rates"] = {
            col_name: round(float(col_data.get("null_rate") or 0.0), 6)
            for col_name, col_data in sorted(columns.items())
        }

        summary = {
            "table_id": table_id,
            "inferred_entity": card["inferred_entity"],
            "process_notes": card["process_notes"],
            "lineage_observations": fds + fks,
        }
        if card.get("row_semantics"):
            summary["row_semantics"] = card["row_semantics"]
        table_summaries.append(summary)

    first_table_id = sorted(pack.get("tables", {}).keys())[0] if pack.get("tables") else None
    if first_table_id is not None:
        first_structural = (pack["tables"][first_table_id] or {}).get("structural") or {}
        issues_summary = _preexisting_issues_summary(
            issues_path,
            int(first_structural.get("row_count", 0)),
            int(first_structural.get("column_count", 0)),
        )
    else:
        issues_summary = _preexisting_issues_summary(issues_path, 0, 0)

    doc["dataset_card"] = {
        "domain": str(fingerprint.get("domain_tag") or "").strip() or _domain_tag(l2_catalog),
        "domain_human_confirmed": bool(fingerprint.get("human_override")),
        "human_notes": human_notes,
        "table_summaries": table_summaries,
        "preexisting_issues_summary": issues_summary,
        "l2_rule_summary": _l2_rule_summary(l2_catalog),
    }
    doc["_meta"]["dataset_card_source"] = dataset_card_source
    return doc


def _head_tail_random_samples(run_dir: Path, table_id: str, n: int, seed: int) -> list[dict]:
    """Return a deterministic raw-row sample, deduped and in table order.

    The sample is the first ``n`` rows, the last ``n`` rows and ``2n`` random rows
    from the middle.

    Head/tail expose any time-ordered or sequential structure (start vs end of the
    table); the random middle rows surface what else the table may contain. Selection
    is positional (``iloc``) so it is independent of the table's index, and the random
    draw is seeded for reproducibility. Shared verbatim by all three streams.
    """
    table_path = run_dir / "00_tables" / f"{table_id}.parquet"
    if not table_path.exists():
        return []
    df = pd.read_parquet(table_path)
    if df.empty:
        return []

    total = len(df)
    if total <= 4 * n:
        # Small table: show every row, in order, rather than re-sampling.
        chosen = set(range(total))
    else:
        chosen = set(range(n)) | set(range(total - n, total))
        middle = [i for i in range(total) if i not in chosen]
        k = min(2 * n, len(middle))
        if k > 0:
            rng = np.random.default_rng(seed)
            picked = rng.choice(len(middle), size=k, replace=False)
            chosen |= {middle[int(i)] for i in picked}

    rows = []
    for pos in sorted(chosen):
        row = df.iloc[pos]
        rows.append({str(col): _json_safe(value) for col, value in row.to_dict().items()})
    return rows


def _llm_dataset_card(
    llm: Any,
    config: Level2Config,
    *,
    domain_tag: str,
    table_id: str,
    columns: dict,
    sample_values: Any,
    fds: Any,
    fks: Any,
    human_notes: str = "",
) -> dict:
    """Ask the injected LLM for a small structured dataset-card block."""
    notes_block = (
        f"Human-provided notes about this data (authoritative — take into account): {human_notes}\n"
        if human_notes
        else ""
    )
    prompt = (
        f"Domain tag: {domain_tag or 'general'}\n"
        f"Table: {table_id}\n"
        f"Columns: {json.dumps(sorted(columns.keys()))}\n"
        f"Sample distinct values: {json.dumps(sample_values, sort_keys=True)}\n"
        f"Functional dependencies: {json.dumps(fds)}\n"
        f"Candidate foreign keys: {json.dumps(fks)}\n"
        f"{notes_block}"
        "\n"
        "Return a JSON object with keys inferred_entity (short noun phrase), "
        "row_semantics (one sentence), and process_notes (list of short sentences). "
        "Output JSON only."
    )
    raw = llm.complete(
        prompt,
        model=config.oracle_model,
        temperature=config.temperature,
        reasoning="off",
        max_tokens=512,
    )
    parsed = _extract_json_object(raw)
    if not isinstance(parsed, dict):
        raise ValueError("dataset-card LLM output was not valid JSON")
    inferred_entity = str(parsed.get("inferred_entity") or "").strip()
    row_semantics = str(parsed.get("row_semantics") or "").strip()
    process_notes = parsed.get("process_notes") or []
    if not isinstance(process_notes, list):
        process_notes = [str(process_notes)]
    return {
        "inferred_entity": inferred_entity or "dataset row",
        "row_semantics": row_semantics,
        "process_notes": [str(item) for item in process_notes if str(item).strip()],
    }


def _template_dataset_card(structural: dict[str, Any], table_id: str, columns: dict[str, Any]) -> dict:
    entity, pk_col = _infer_entity(structural, table_id)
    row_semantics = (
        f"This table contains one row per {entity}."
        if pk_col is None
        else f"This table contains one row per {entity}, indexed by {pk_col}."
    )
    return {
        "inferred_entity": entity,
        "row_semantics": row_semantics,
        "process_notes": _process_notes(columns, table_id),
    }


def _load_pack(run_dir: Path) -> dict:
    pack_path = Path(run_dir) / "01_profiling_pack.json"
    if not pack_path.exists():
        raise FileNotFoundError(f"Profiling pack not found: {pack_path}")
    return json.loads(pack_path.read_text())


def _load_domain_fingerprint(run_dir: Path) -> dict:
    """Read the domain fingerprint, with any human override and notes, from the context-bundles artefact.

    Returns {} when it has not been written yet.
    """
    path = Path(run_dir) / ARTEFACT_CONTEXT_BUNDLES
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    bundles = list(payload.get("bundles") or [])
    if not bundles:
        return {}
    return dict((bundles[0] or {}).get("dataset_fingerprint") or {})


def _base_doc(run_dir: Path, name: str, tables: dict[str, Any]) -> dict:
    return {
        "schema_version": _SCHEMA_VERSIONS[name],
        "stream_kind": _STREAM_KINDS[name],
        "pipeline_version": PIPELINE_VERSION,
        "_meta": {
            "generated_at": _iso_now(),
            "run_id": Path(run_dir).name,
        },
        "tables": tables,
    }


def _fd_constraints(relationships: dict[str, Any]) -> list[str]:
    constraints: list[str] = []
    for fd in sorted(
        relationships.get("functional_dependencies") or [],
        key=lambda item: (tuple(item.get("lhs") or []), str(item.get("rhs") or "")),
    ):
        lhs = list(fd.get("lhs") or [])
        rhs = str(fd.get("rhs") or "")
        support = fd.get("support_rate")
        support_text = f" (support {float(support):.1%})" if support is not None else ""
        constraints.append(f"{', '.join(lhs)} determine {rhs}{support_text}.")
    return constraints


def _fk_constraints(relationships: dict[str, Any]) -> list[str]:
    constraints: list[str] = []
    fk_triples: set[tuple[str, str, str]] = set()
    for fk in sorted(
        relationships.get("candidate_foreign_keys") or [],
        key=lambda item: (
            str(item.get("from_col") or ""),
            str(item.get("to_table") or ""),
            str(item.get("to_col") or ""),
        ),
    ):
        fk_triples.add((str(fk.get("from_col") or ""), str(fk.get("to_table") or ""), str(fk.get("to_col") or "")))
        score = fk.get("combined_score")
        score_text = f" (score {float(score):.2f})" if score is not None else ""
        ind_text = " — inclusion-confirmed" if fk.get("ind_confirmed") else ""
        constraints.append(
            f"{fk.get('from_col')} likely references {fk.get('to_table')}.{fk.get('to_col')}{score_text}{ind_text}."
        )
    # Exact inclusion dependencies whose columns were *not* name-similar enough
    # to surface as FK candidates — still a referential signal worth stating.
    for ind in sorted(
        relationships.get("inclusion_dependencies") or [],
        key=lambda item: (
            str(item.get("from_col") or ""),
            str(item.get("to_table") or ""),
            str(item.get("to_col") or ""),
        ),
    ):
        if not ind.get("exact"):
            continue
        triple = (str(ind.get("from_col") or ""), str(ind.get("to_table") or ""), str(ind.get("to_col") or ""))
        if triple in fk_triples:
            continue
        constraints.append(
            f"Every {ind.get('from_col')} value is contained in "
            f"{ind.get('to_table')}.{ind.get('to_col')} (inclusion dependency)."
        )
    return constraints


def _observed_ranges(columns: dict[str, Any]) -> dict[str, dict[str, Any]]:
    observed: dict[str, dict[str, Any]] = {}
    for col_name, col_data in sorted(columns.items()):
        distributional = col_data.get("distributional") or {}
        numeric = distributional.get("numeric") or {}
        if numeric:
            observed[col_name] = {
                "min": _json_safe(numeric.get("min") if numeric.get("min") is not None else numeric.get("p1")),
                "max": _json_safe(numeric.get("max") if numeric.get("max") is not None else numeric.get("p99")),
            }
        else:
            categorical = distributional.get("categorical") or {}
            top_k = categorical.get("top_k") or []
            if top_k:
                observed[col_name] = {
                    "sample_values": [_json_safe(item.get("value")) for item in top_k[:5]],
                }
    return observed


def _l2_rule_summary(l2_catalog: dict) -> dict:
    tiers = l2_catalog.get("tiers") or {}
    counts = {tier: len(list(items or [])) for tier, items in tiers.items()}
    top_rules: dict[str, list[str]] = {}
    for tier in ("HARD_CONSTRAINT", "SOFT_EXPECTATION"):
        entries = list(tiers.get(tier) or [])
        top_rules[tier] = [
            str(entry.get("natural_language") or "")
            for entry in entries[:3]
            if str(entry.get("natural_language") or "").strip()
        ]
    return {
        "counts_per_tier": counts,
        "top_ranked_rules": top_rules,
    }


def _domain_tag(l2_catalog: dict) -> str:
    tiers = l2_catalog.get("tiers") or {}
    for tier in ("HARD_CONSTRAINT", "SOFT_EXPECTATION", "DOMAIN_ANOMALY_FLAG"):
        entries = list(tiers.get(tier) or [])
        if entries:
            return str(entries[0].get("domain_inferred") or "")
    return ""


def _distinct_values(run_dir: Path, table_id: str, columns: dict[str, Any], max_distinct: int) -> dict[str, list[Any]]:
    table_path = Path(run_dir) / "00_tables" / f"{table_id}.parquet"
    if not table_path.exists():
        return {}
    df = pd.read_parquet(table_path)
    values: dict[str, list[Any]] = {}
    for col_name in sorted(columns):
        if col_name not in df.columns:
            continue
        unique = list(pd.Series(df[col_name]).drop_duplicates().head(max_distinct))
        values[col_name] = [_json_safe(value) for value in unique]
    return values


def _extract_json_object(raw: str) -> Any:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                return None
    return None


def _existing_generated_at(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    meta = doc.get("_meta") or {}
    value = meta.get("generated_at")
    return str(value) if value else None


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    return str(value)
