# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 6 — Stream 3 (Fully documented) generator.

Streams 1+2 plus a dataset card with inferred entity, row semantics,
process notes, lineage observations, and pre-existing issues summary.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from verity_builder.streams.stream2 import Stream2Generator

_SCHEMA_VERSION = "stream3/1.0"

_PK_SUFFIX_RE = re.compile(r"^(.+?)(?:_id|_uuid|_key)$", re.IGNORECASE)
_ORDERING_MIN_SUPPORT = 0.98


def _infer_entity(structural: dict[str, Any], table_id: str) -> tuple[str, str | None]:
    """Return (entity_name, pk_column).

    Priority:
    1. Candidate single PK named *_id / *_uuid → strip suffix.
    2. First candidate single PK (any name) → use as-is.
    3. Most frequent semantic type among columns.
    4. Table ID as fallback.
    """
    candidate_keys = structural.get("candidate_keys") or {}
    single_pks = candidate_keys.get("single") or []
    col_profiles = structural.get("columns") or {}

    for pk in sorted(single_pks):
        m = _PK_SUFFIX_RE.match(pk)
        if m:
            return m.group(1).lower().replace("_", " "), pk

    if single_pks:
        pk = sorted(single_pks)[0]
        return pk.lower().replace("_", " "), pk

    type_counts: dict[str, int] = {}
    for cdata in col_profiles.values():
        st = cdata.get("inferred_semantic_type")
        if st and st != "unknown":
            type_counts[st] = type_counts.get(st, 0) + 1
    if type_counts:
        dominant = max(sorted(type_counts), key=lambda t: type_counts[t])
        label = dominant.replace("_", " ")
        return label, None

    return table_id.lower().replace("_", " "), None


def _row_semantics(entity: str, pk_col: str | None) -> str | None:
    if pk_col is None:
        return None
    return f"This table contains one row per {entity}, indexed by {pk_col}."


def _process_notes(
    col_profiles: dict[str, Any],
    table_id: str,
) -> list[str]:
    notes: list[str] = []
    seen_weekend_excluded = False
    for col_name in sorted(col_profiles.keys()):
        col_data = col_profiles[col_name]
        temporal = col_data.get("temporal") or {}
        if not temporal:
            continue
        if temporal.get("weekend_excluded") and not seen_weekend_excluded:
            notes.append("Data appears to be ingested on business days only.")
            seen_weekend_excluded = True
        if temporal.get("monotonicity") == "non_decreasing":
            notes.append(
                f"Column {col_name} is monotonically non-decreasing — likely an insertion or sequence timestamp."
            )
    return notes


def _lineage_observations(
    relationships: dict[str, Any],
    col_profiles: dict[str, Any],
) -> list[str]:
    obs: list[str] = []

    for pair in sorted(
        (relationships.get("ordering_pairs") or []),
        key=lambda p: (p.get("col_a", ""), p.get("col_b", "")),
    ):
        support = float(pair.get("support_rate", 0.0))
        if support < _ORDERING_MIN_SUPPORT:
            continue
        col_a = pair.get("col_a", "")
        col_b = pair.get("col_b", "")
        direction = pair.get("direction", "a_le_b")
        if direction == "a_le_b":
            obs.append(
                f"Column {col_b} is always ≥ column {col_a} "
                f"({support:.1%} support); likely a derived or downstream timestamp."
            )
        else:
            obs.append(
                f"Column {col_a} is always ≥ column {col_b} "
                f"({support:.1%} support); likely a derived or downstream timestamp."
            )

    for combo in sorted(
        (relationships.get("linear_combinations") or []),
        key=lambda c: c.get("target", ""),
    ):
        target = combo.get("target", "")
        sources = combo.get("sources") or []
        r2 = float(combo.get("r_squared", 0.0))
        sources_str = ", ".join(sources)
        obs.append(f"Column {target} is approximately a linear function of {sources_str} (R²={r2:.3f}).")

    return obs


def _preexisting_issues_summary(
    issues_path: Path,
    row_count: int,
    col_count: int,
) -> dict[str, Any]:
    if not issues_path.exists():
        return {
            "masked_cell_rate": 0.0,
            "masked_row_rate": 0.0,
            "note": "Approximately 0% of cells exhibited quality signals.",
        }

    issues = json.loads(issues_path.read_text())
    total_cells = row_count * col_count if row_count > 0 and col_count > 0 else 1

    flagged_cells = 0
    flagged_rows: set[int] = set()

    for table_data in (issues.get("tables") or {}).values():
        cells_flagged = table_data.get("cells_flagged") or {}
        for col_flags in cells_flagged.values():
            row_ids = col_flags.get("row_ids") or []
            flagged_cells += len(row_ids)
            flagged_rows.update(int(r) for r in row_ids)

    masked_cell_rate = round(flagged_cells / total_cells, 6) if total_cells > 0 else 0.0
    masked_row_rate = round(len(flagged_rows) / row_count, 6) if row_count > 0 else 0.0

    pct = round(masked_cell_rate * 100)
    note = f"Approximately {pct}% of cells exhibited quality signals."

    return {
        "masked_cell_rate": masked_cell_rate,
        "masked_row_rate": masked_row_rate,
        "note": note,
    }


class Stream3Generator:
    """Generate the fully-documented stream document for a run."""

    def generate(self, run_dir: Path) -> dict[str, Any]:
        """Build the stream 3 document from a run's profiling pack and stage 2 summary.

        Raises:
            FileNotFoundError: If the profiling pack is missing.
        """
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(f"Profiling pack not found: {pack_path}. Run Stage 1 (profiling) before Stage 6.")
        pack = json.loads(pack_path.read_text())
        issues_path = run_dir / "02_pre_existing_issues.json"

        # Reuse Stream2 for the tables block
        s2 = Stream2Generator()
        s2_doc = s2.generate(run_dir)

        table_summaries: list[dict[str, Any]] = []

        for table_id in sorted(pack.get("tables", {}).keys()):
            table_data = pack["tables"][table_id]
            structural = table_data.get("structural") or {}
            relationships = table_data.get("relationships") or {}
            col_profiles = structural.get("columns") or {}
            row_count = int(structural.get("row_count", 0))
            col_count = int(structural.get("column_count", len(col_profiles)))

            entity, pk_col = _infer_entity(structural, table_id)
            row_sem = _row_semantics(entity, pk_col)
            notes = _process_notes(col_profiles, table_id)
            lineage = _lineage_observations(relationships, col_profiles)
            issues_summary = _preexisting_issues_summary(issues_path, row_count, col_count)

            summary: dict[str, Any] = {
                "table_id": table_id,
                "inferred_entity": entity,
                "process_notes": notes,
                "lineage_observations": lineage,
            }
            if row_sem is not None:
                summary["row_semantics"] = row_sem

            table_summaries.append(summary)

        # Size the top-level issues summary by the first table in sorted order. Flags are
        # counted over every table, so its rates are exact for single-table runs only.
        first_table_id = sorted(pack.get("tables", {}).keys())[0] if pack.get("tables") else None
        if first_table_id:
            ft_structural = pack["tables"][first_table_id].get("structural") or {}
            ft_row_count = int(ft_structural.get("row_count", 0))
            ft_col_count = int(ft_structural.get("column_count", 0))
            top_summary = _preexisting_issues_summary(issues_path, ft_row_count, ft_col_count)
        else:
            top_summary = {
                "masked_cell_rate": 0.0,
                "masked_row_rate": 0.0,
                "note": "Approximately 0% of cells exhibited quality signals.",
            }

        dataset_card: dict[str, Any] = {
            "table_summaries": table_summaries,
            "preexisting_issues_summary": top_summary,
        }

        doc = dict(s2_doc)
        doc["schema_version"] = _SCHEMA_VERSION
        doc["stream_kind"] = "fully_documented"
        doc["_meta"] = {
            "generated_at": datetime.now(UTC).isoformat(),
            "run_id": run_dir.name,
        }
        doc["dataset_card"] = dataset_card
        return doc

    def generate_and_save(self, run_dir: Path) -> Path:
        """Build the stream 3 document and write it to the run directory."""
        doc = self.generate(run_dir)
        out_path = run_dir / "06_stream3.json"
        out_path.write_text(json.dumps(doc, indent=2, sort_keys=False))
        return out_path
