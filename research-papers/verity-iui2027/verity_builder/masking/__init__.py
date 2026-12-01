# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 2 pre-existing issues masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.masking.detectors import (
    detect_fd_violations,
    detect_format_patterns,
    detect_lexical_anomalies,
    detect_outliers,
    detect_type_consistency,
)
from verity_builder.masking.ensemble import ColumnSignal, aggregate_table_flags
from verity_builder.masking.mask_writer import write_mask_parquet

_SCHEMA_VERSION = "pre_existing_issues/1.0"
_MASK_SCHEMA_VERSION = "pre_existing_mask/1.0"
_DETECTOR_VERSIONS = {
    "type_consistency": "1.0",
    "outlier": "1.0",
    "format_pattern": "1.0",
    "fd_violation": "1.0",
    "lexical_anomaly": "1.0",
}
_OUTPUT_NAME = "02_pre_existing_issues.json"


class PreExistingIssuesArtifact(BaseModel):
    schema_version: str
    pipeline_version: str
    tables: dict[str, Any]


class PreExistingIssuesMasker:
    """Stage 2: flag cells that look wrong before any rule is mined, without changing the data."""

    def __init__(self, repo: ArtifactRepository, seed: int = 42) -> None:
        """Create the masker.

        Args:
            repo: Artefact registry of the runs.
            seed: Run seed.
        """
        self._repo = repo
        self._seed = seed

    def run(self, run_id: str) -> dict[str, Any]:
        """Run every detector on every table of a run and write the masks and the summary.

        Raises:
            FileNotFoundError: If the profiling pack is missing.
            ValueError: If the profiling pack is not sealed.
        """
        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(f"Profiling pack not found at {pack_path}. Run Stage 1 first.")

        pack = json.loads(pack_path.read_text())
        if not bool((pack.get("pipeline_metadata") or {}).get("profiling_pack_sealed")):
            raise ValueError("Stage 2 requires a sealed 01_profiling_pack.json from Stage 1.")

        summary: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "tables": {},
        }
        masks_dir = run_dir / "02_masks"
        masks_dir.mkdir(parents=True, exist_ok=True)

        for table_id in sorted(pack.get("tables", {})):
            table_data = pack["tables"][table_id]
            parquet_path = run_dir / "00_tables" / f"{table_id}.parquet"
            frame = pd.read_parquet(parquet_path).reset_index(drop=True)
            structural = (table_data.get("structural") or {}).get("columns") or {}
            relationships = table_data.get("relationships") or {}
            column_names = list(frame.columns)

            signals = self._collect_flags(table_id, frame, structural, relationships)
            ensemble = aggregate_table_flags(
                table_id=table_id,
                column_names=column_names,
                frame=frame,
                signals=signals,
            )

            mask_path = masks_dir / f"{table_id}.parquet"
            write_mask_parquet(mask_path, ensemble.final_mask)
            self._repo.put(
                run_id=run_id,
                stage="stage2",
                name=f"mask_{table_id}",
                payload=mask_path.read_bytes(),
                schema_version=_MASK_SCHEMA_VERSION,
            )

            total_cells = max(frame.shape[0] * max(frame.shape[1], 1), 1)
            masked_cell_count = int(ensemble.final_mask.sum())
            masked_row_count = int(ensemble.row_mask.sum())
            masked_cell_rate = masked_cell_count / total_cells
            masked_row_rate = masked_row_count / max(len(frame), 1)
            warning = masked_cell_rate > 0.25

            summary["tables"][table_id] = {
                "cells_flagged": ensemble.cells_flagged,
                "rows_masked": [int(row_id) for row_id in ensemble.row_mask.nonzero()[0].tolist()],
                "detector_agreement_distribution": ensemble.agreement_distribution,
                "masked_cell_count": masked_cell_count,
                "masked_row_count": masked_row_count,
                "masked_cell_rate": round(masked_cell_rate, 6),
                "masked_row_rate": round(masked_row_rate, 6),
                "dataset_quality_warning": warning,
                "dataset_quality_warning_reason": (
                    "More than 25% of cells flagged; data quality is poor and may affect rule reliability."
                    if warning
                    else None
                ),
                "detector_versions": dict(_DETECTOR_VERSIONS),
                "detector_breakdown": ensemble.detector_breakdown,
            }

        output_path = run_dir / _OUTPUT_NAME
        # Compact (no indentation): on large tables the cells_flagged maps hold
        # one entry per suspect cell, so pretty-printing dominates both the
        # serialise time and the on-disk size. sort_keys keeps it deterministic.
        output_path.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")))
        self._repo.put(
            run_id=run_id,
            stage="stage2",
            name="pre_existing_issues",
            payload=PreExistingIssuesArtifact(**summary),
            schema_version=_SCHEMA_VERSION,
        )
        return summary

    def _collect_flags(
        self,
        table_id: str,
        frame: pd.DataFrame,
        structural: dict[str, dict[str, Any]],
        relationships: dict[str, Any],
    ) -> list[ColumnSignal]:
        signals: list[ColumnSignal] = []
        signals.extend(detect_type_consistency(table_id, frame, structural))
        signals.extend(detect_outliers(table_id, frame, structural))
        signals.extend(detect_format_patterns(table_id, frame, structural))
        signals.extend(detect_fd_violations(table_id, frame, relationships))
        signals.extend(detect_lexical_anomalies(table_id, frame, structural))
        return signals


def load_summary(run_dir: Path) -> dict[str, Any] | None:
    """Return the stage 2 summary of a run, or None if stage 2 has not run."""
    path = run_dir / _OUTPUT_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text())


__all__ = ["PreExistingIssuesMasker", "load_summary"]
