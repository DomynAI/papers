# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 6 — Stream 2 (Glossary-augmented) generator.

Stream 1 plus inferred semantic types, template-generated descriptions,
plausible value ranges, and relationship hints.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.streams.stream1 import _build_column_entry
from verity_builder.streams.templates import (
    column_description,
    inferred_unit_or_format,
    plausible_value_range,
)

_SCHEMA_VERSION = "stream2/1.0"

_ORDERING_MIN_SUPPORT = 0.98
_FD_MIN_SUPPORT = 0.99
_FK_MIN_SCORE = 0.85


def _build_column_relationships(
    col_name: str,
    relationships: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect relationship entries for col_name from the table relationships block."""
    result: list[dict[str, Any]] = []

    for pair in relationships.get("ordering_pairs") or []:
        support = float(pair.get("support_rate", 0.0))
        if support < _ORDERING_MIN_SUPPORT:
            continue
        col_a = pair.get("col_a", "")
        col_b = pair.get("col_b", "")
        if col_name not in (col_a, col_b):
            continue
        other = col_b if col_name == col_a else col_a
        result.append(
            {
                "kind": "ordering",
                "peers": [col_a, col_b],
                "support_or_score": round(support, 6),
            }
        )

    for fd in relationships.get("functional_dependencies") or []:
        support = float(fd.get("support_rate", 0.0))
        if support < _FD_MIN_SUPPORT:
            continue
        lhs: list[str] = fd.get("lhs") or []
        rhs: str = fd.get("rhs", "")
        if col_name not in lhs and col_name != rhs:
            continue
        peers = sorted(set(lhs) | {rhs} - {col_name})
        result.append(
            {
                "kind": "fd",
                "peers": peers,
                "support_or_score": round(support, 6),
            }
        )

    for fk in relationships.get("candidate_foreign_keys") or []:
        score = float(fk.get("combined_score", 0.0))
        if score < _FK_MIN_SCORE:
            continue
        from_col = fk.get("from_col", "")
        to_col = fk.get("to_col", "")
        to_table = fk.get("to_table", "")
        if col_name != from_col:
            continue
        peer = f"{to_table}.{to_col}" if to_table else to_col
        result.append(
            {
                "kind": "fk_candidate",
                "peers": [peer],
                "support_or_score": round(score, 6),
            }
        )

    return result


def _augment_column(
    col_name: str,
    col_data: dict[str, Any],
    relationships: dict[str, Any],
) -> dict[str, Any]:
    base = _build_column_entry(col_name, col_data)

    semantic_type = col_data.get("inferred_semantic_type") or "unknown"
    confidence = float(col_data.get("semantic_type_confidence") or 0.0)
    evidence = col_data.get("semantic_type_evidence") or {}
    distributional = col_data.get("distributional") or {}
    null_rate = float(col_data.get("null_rate") or 0.0)

    base["inferred_semantic_type"] = semantic_type
    base["semantic_type_confidence"] = round(confidence, 6)
    base["description"] = column_description(
        col_name=col_name,
        semantic_type=semantic_type,
        confidence=confidence,
        evidence=evidence,
        null_rate=null_rate,
        distributional=distributional,
    )

    unit = inferred_unit_or_format(semantic_type)
    if unit is not None:
        base["inferred_unit_or_format"] = unit

    val_range = plausible_value_range(semantic_type, distributional)
    if val_range is not None:
        base["plausible_value_range"] = val_range

    rels = _build_column_relationships(col_name, relationships)
    if rels:
        base["relationships"] = rels

    return base


class Stream2Generator:
    """Generate the glossary-augmented stream document for a run."""

    def generate(self, run_dir: Path) -> dict[str, Any]:
        """Build the stream 2 document from a run's profiling pack.

        Raises:
            FileNotFoundError: If the profiling pack is missing.
        """
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(f"Profiling pack not found: {pack_path}. Run Stage 1 (profiling) before Stage 6.")
        pack = json.loads(pack_path.read_text())

        tables: dict[str, Any] = {}
        for table_id in sorted(pack.get("tables", {}).keys()):
            table_data = pack["tables"][table_id]
            structural = table_data.get("structural") or {}
            col_profiles = structural.get("columns") or {}
            relationships = table_data.get("relationships") or {}

            columns = [
                _augment_column(col_name, col_data, relationships)
                for col_name, col_data in sorted(col_profiles.items())
            ]

            tables[table_id] = {
                "table_name": table_id,
                "row_count": int(structural.get("row_count", 0)),
                "column_count": int(structural.get("column_count", len(col_profiles))),
                "columns": columns,
            }

        return {
            "schema_version": _SCHEMA_VERSION,
            "stream_kind": "glossary_augmented",
            "pipeline_version": PIPELINE_VERSION,
            "_meta": {
                "generated_at": datetime.now(UTC).isoformat(),
                "run_id": run_dir.name,
            },
            "tables": tables,
        }

    def generate_and_save(self, run_dir: Path) -> Path:
        """Build the stream 2 document and write it to the run directory."""
        doc = self.generate(run_dir)
        out_path = run_dir / "06_stream2.json"
        out_path.write_text(json.dumps(doc, indent=2, sort_keys=False))
        return out_path
