# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 6 — Stream 1 (Schema-only) generator.

Projects structural + numeric quantiles from 01_profiling_pack.json.
No descriptive prose. Columns are listed in sorted key order for determinism.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from verity_builder.core.versioning import PIPELINE_VERSION

_SCHEMA_VERSION = "stream1/1.0"
_NUMERIC_DTYPES = {"int64", "int32", "float64", "float32"}


def _build_column_entry(col_name: str, col_data: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": col_name,
        "physical_dtype": col_data.get("physical_dtype", "string"),
        "null_rate": round(float(col_data.get("null_rate", 0.0)), 6),
        "distinct_count": int(col_data.get("distinct_count", 0)),
    }

    if col_data.get("physical_dtype") in _NUMERIC_DTYPES:
        numeric = (col_data.get("distributional") or {}).get("numeric") or {}
        p5 = numeric.get("p5")
        p50 = numeric.get("p50")
        p95 = numeric.get("p95")
        if p5 is not None and p50 is not None and p95 is not None:
            entry["basic_quantiles"] = {
                "p5": round(float(p5), 6),
                "p50": round(float(p50), 6),
                "p95": round(float(p95), 6),
            }

    cat = (col_data.get("distributional") or {}).get("categorical") or {}
    if cat:
        card_class = col_data.get("cardinality_class")
        if card_class:
            entry["cardinality_class"] = card_class
        top_k = cat.get("top_k") or []
        if top_k:
            coverage = round(float(cat.get("coverage_top_k") or 0.0), 4)
            entry["observed_domain"] = {
                "values": [item["value"] for item in top_k],
                "coverage": coverage,
            }

    return entry


class Stream1Generator:
    """Generate the schema-only stream document for a run."""

    def generate(self, run_dir: Path) -> dict[str, Any]:
        """Build the stream1 document from 01_profiling_pack.json.

        Parameters
        ----------
        run_dir:
            Path to the run directory (contains 01_profiling_pack.json).

        Returns:
        -------
        dict
            The stream1 document (not yet written to disk).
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

            columns = [_build_column_entry(col_name, col_data) for col_name, col_data in sorted(col_profiles.items())]

            tables[table_id] = {
                "table_name": table_id,
                "row_count": int(structural.get("row_count", 0)),
                "column_count": int(structural.get("column_count", len(col_profiles))),
                "columns": columns,
            }

        return {
            "schema_version": _SCHEMA_VERSION,
            "stream_kind": "schema_only",
            "pipeline_version": PIPELINE_VERSION,
            "_meta": {
                "generated_at": datetime.now(UTC).isoformat(),
                "run_id": run_dir.name,
            },
            "tables": tables,
        }

    def generate_and_save(self, run_dir: Path) -> Path:
        """Generate stream1 and write to 06_stream1.json in run_dir."""
        doc = self.generate(run_dir)
        out_path = run_dir / "06_stream1.json"
        out_path.write_text(json.dumps(doc, indent=2, sort_keys=False))
        return out_path
