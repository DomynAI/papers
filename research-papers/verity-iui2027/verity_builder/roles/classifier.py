# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 3 column-role classifier and manifest writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.masking.mask_writer import read_mask_parquet
from verity_builder.roles.matrix import RoleMatrix

_SCHEMA_VERSION = "column_role_manifest/1.0"
_OUTPUT_NAME = "03_column_role_manifest.json"
_MATRIX_PATH = "verity_builder/roles/matrix_v1.json"
_PK_TYPES = {"identifier", "uuid", "integer_string"}
_FK_TYPES = {"identifier", "uuid", "integer_string", "currency_code", "country_code"}
_MUST_COVER = ("PRIMARY_KEY", "DATE_TIMESTAMP", "NUMERIC_MEASURE", "CATEGORICAL_STATUS")
_FORMATTED_TYPES = {"email", "uuid", "postal_code", "phone", "integer_string", "decimal_string", "date", "datetime"}
_ROLE_ORDER = [
    "PRIMARY_KEY",
    "FOREIGN_KEY",
    "DATE_TIMESTAMP",
    "DERIVED_NUMERIC",
    "PROBABILITY_SCORE",
    "NUMERIC_MEASURE",
    "SIGNED_NUMERIC",
    "GEO_COORDINATE_LAT",
    "GEO_COORDINATE_LON",
    "CATEGORICAL_STATUS",
    "CODE_STANDARD",
    "BOOLEAN",
    "FORMATTED_STRING",
    "IDENTIFIER_STRING",
    "URL_LINK",
    "FREE_TEXT",
    "UNKNOWN",
]
_ROLE_PRECEDENCE = {
    "PRIMARY_KEY": 1,
    "FOREIGN_KEY": 2,
    "DATE_TIMESTAMP": 3,
    "DERIVED_NUMERIC": 4,
    "PROBABILITY_SCORE": 4,
    "NUMERIC_MEASURE": 4,
    "SIGNED_NUMERIC": 4,
    "GEO_COORDINATE_LAT": 4,
    "GEO_COORDINATE_LON": 4,
    "CATEGORICAL_STATUS": 5,
    "CODE_STANDARD": 5,
    "BOOLEAN": 5,
    "FORMATTED_STRING": 6,
    "IDENTIFIER_STRING": 6,
    "URL_LINK": 6,
    "FREE_TEXT": 7,
    "UNKNOWN": 99,
}


def _tokens(name: str) -> set[str]:
    lowered = name.lower()
    for separator in ("-", "/", "."):
        lowered = lowered.replace(separator, "_")
    return {token for token in lowered.split("_") if token}


def _to_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _distinct_ratio(column: dict[str, Any]) -> float:
    row_count = int(column.get("row_count") or 0)
    if row_count <= 0:
        return 0.0
    return float(column.get("distinct_count") or 0) / row_count


def _pattern_match_rate(column: dict[str, Any]) -> float:
    evidence = column.get("semantic_type_evidence") or {}
    pattern = evidence.get("pattern_match") or {}
    return float(pattern.get("match_rate") or 0.0)


def _pattern_name(column: dict[str, Any]) -> str:
    evidence = column.get("semantic_type_evidence") or {}
    pattern = evidence.get("pattern_match") or {}
    return str(pattern.get("name") or "")


def _numeric_distribution(column: dict[str, Any]) -> dict[str, Any]:
    return (column.get("distributional") or {}).get("numeric") or {}


def _candidate_fk_score(relationships: dict[str, Any], column_name: str) -> float:
    scores = [
        float(candidate.get("combined_score") or 0.0)
        for candidate in (relationships.get("candidate_foreign_keys") or [])
        if candidate.get("from_col") == column_name
    ]
    return max(scores, default=0.0)


def _derived_combo(relationships: dict[str, Any], column_name: str) -> dict[str, Any] | None:
    combos = [combo for combo in (relationships.get("linear_combinations") or []) if combo.get("target") == column_name]
    if not combos:
        return None
    return sorted(combos, key=lambda combo: float(combo.get("r_squared") or 0.0), reverse=True)[0]


class ColumnRoleClassifier:
    """Stage 3: assign each column a functional role from its profile."""

    def __init__(self, repo: ArtifactRepository, seed: int = 42, matrix: RoleMatrix | None = None) -> None:
        """Create the classifier.

        Args:
            repo: Artefact registry of the runs.
            seed: Run seed.
            matrix: Role-to-error-type matrix; defaults to the shipped one.
        """
        self._repo = repo
        self._seed = seed
        self._matrix = matrix or RoleMatrix.load()

    def run(self, run_id: str) -> dict[str, Any]:
        """Assign roles for every table of a run and write the column role manifest.

        Raises:
            FileNotFoundError: If the stage 1 or stage 2 output is missing.
        """
        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        summary_path = run_dir / "02_pre_existing_issues.json"
        if not pack_path.exists():
            raise FileNotFoundError(f"Profiling pack not found at {pack_path}. Run Stage 1 first.")
        if not summary_path.exists():
            raise FileNotFoundError(f"Data health summary not found at {summary_path}. Run Stage 2 first.")

        pack = json.loads(pack_path.read_text())
        if not bool((pack.get("pipeline_metadata") or {}).get("profiling_pack_sealed")):
            raise ValueError("Stage 3 requires a sealed 01_profiling_pack.json from Stage 1.")

        table_count = len(pack.get("tables") or {})
        manifest: dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "tables": {},
            "matrix_version": self._matrix.version,
            "matrix_path": _MATRIX_PATH,
            "coverage_summary": {"role_counts": {}, "by_role": {}},
            "warnings": [],
        }

        role_counts = dict.fromkeys(_ROLE_PRECEDENCE, 0)
        for table_id, table_data in sorted((pack.get("tables") or {}).items()):
            frame = pd.read_parquet(run_dir / "00_tables" / f"{table_id}.parquet").reset_index(drop=True)
            mask_path = run_dir / "02_masks" / f"{table_id}.parquet"
            mask = read_mask_parquet(mask_path, column_count=len(frame.columns))
            columns = (table_data.get("structural") or {}).get("columns") or {}
            relationships = table_data.get("relationships") or {}
            table_context = {
                "candidate_keys": ((table_data.get("structural") or {}).get("candidate_keys") or {}),
                "relationships": relationships,
                "table_id": table_id,
            }
            col_indices = {str(name): idx for idx, name in enumerate(frame.columns)}

            table_manifest = {"columns": {}}
            for column_name, column in sorted(columns.items()):
                context = {
                    "dataset": {"table_count": table_count, "multi_table": table_count > 1},
                    "table": table_context,
                    "column": column,
                    "column_name": column_name,
                    "semantic_type": column.get("inferred_semantic_type"),
                }
                role, precedence, evidence = self._classify_column(context)
                evaluated_matrix = self._matrix.evaluate(role, context)
                col_idx = col_indices[column_name]
                eligible_mask = (~frame[column_name].isna().to_numpy()) & (~mask[:, col_idx])
                table_manifest["columns"][column_name] = {
                    "role": role,
                    "role_precedence": precedence,
                    "role_evidence": evidence,
                    "applicable_rule_types": evaluated_matrix["applicable"],
                    "eligible_cell_count": int(eligible_mask.sum()),
                }
                role_counts[role] = role_counts.get(role, 0) + 1

            manifest["tables"][table_id] = table_manifest

        manifest["coverage_summary"]["role_counts"] = {
            role: count for role, count in role_counts.items() if role != "UNKNOWN"
        }
        for role, count in manifest["coverage_summary"]["role_counts"].items():
            manifest["coverage_summary"]["by_role"][role] = {
                "column_count": count,
                "static_applicable_error_count": len(self._matrix.entry(role).get("applicable") or [])
                + len(self._matrix.entry(role).get("conditional") or {}),
            }
        for role in _MUST_COVER:
            if manifest["coverage_summary"]["role_counts"].get(role, 0) == 0:
                manifest["warnings"].append(
                    {
                        "code": "must_cover_missing",
                        "role": role,
                        "severity": "warning",
                        "message": f"No columns were assigned role {role}; rule coverage for this role type will be unavailable.",  # noqa: E501
                    }
                )

        output_path = run_dir / _OUTPUT_NAME
        output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        self._repo.put(
            run_id=run_id,
            stage="stage3",
            name="column_role_manifest",
            payload=output_path.read_bytes(),
            schema_version=_SCHEMA_VERSION,
        )
        return manifest

    def _classify_column(self, context: dict[str, Any]) -> tuple[str, int, dict[str, Any]]:
        matched: dict[str, list[str]] = {}
        for role in _ROLE_ORDER[:-1]:
            criteria = self._criteria_for_role(role, context)
            if criteria:
                matched[role] = criteria
        if not matched:
            return (
                "UNKNOWN",
                _ROLE_PRECEDENCE["UNKNOWN"],
                {
                    "semantic_type": context.get("semantic_type"),
                    "criteria_passed": ["fallback_unknown"],
                },
            )

        winner = min(matched, key=lambda role: (_ROLE_PRECEDENCE[role], _ROLE_ORDER.index(role)))
        alternatives = [role for role in matched if role != winner]
        evidence: dict[str, Any] = {
            "semantic_type": context.get("semantic_type"),
            "criteria_passed": matched[winner],
        }
        if alternatives:
            evidence["tied_alternatives"] = sorted(
                alternatives,
                key=lambda role: (_ROLE_PRECEDENCE[role], _ROLE_ORDER.index(role)),
            )
        return winner, _ROLE_PRECEDENCE[winner], evidence

    def _criteria_for_role(self, role: str, context: dict[str, Any]) -> list[str]:
        column = context["column"]
        table = context["table"]
        semantic_type = str(context.get("semantic_type") or "")
        physical_dtype = str(column.get("physical_dtype") or "")
        negative_rate = float(_numeric_distribution(column).get("negative_rate") or 0.0)
        distinct_ratio = _distinct_ratio(column)
        pattern_rate = _pattern_match_rate(column)
        pattern_name = _pattern_name(column)
        temporal = column.get("temporal") or {}
        tokens = _tokens(str(context.get("column_name") or ""))
        relationships = table.get("relationships") or {}
        derived = _derived_combo(relationships, str(context.get("column_name") or ""))
        _num = _numeric_distribution(column)
        _p1 = _to_float(_num.get("p1"))
        _p50 = _to_float(_num.get("p50"))
        _p99 = _to_float(_num.get("p99"))
        probability_confirmed = (
            semantic_type == "probability_score"
            and _p1 is not None
            and _p50 is not None
            and _p99 is not None
            and _p1 >= 0.0
            and _p50 <= 1.0
            and _p99 <= 1.0
        )

        if role == "PRIMARY_KEY":
            if (
                bool(column.get("is_candidate_pk"))
                and float(column.get("null_rate") or 0.0) == 0.0
                and int(column.get("distinct_count") or 0) == int(column.get("row_count") or -1)
                and semantic_type in _PK_TYPES
            ):
                return [
                    "is_candidate_pk",
                    "null_rate == 0",
                    "distinct_count == row_count",
                    f"semantic_type == {semantic_type}",
                ]
            return []
        if role == "FOREIGN_KEY":
            fk_score = _candidate_fk_score(relationships, str(context.get("column_name") or ""))
            if semantic_type in _FK_TYPES and fk_score > 0.85:
                return [
                    f"candidate_fk_score == {fk_score:.3f}",
                    f"semantic_type == {semantic_type}",
                ]
            return []
        if role == "DATE_TIMESTAMP":
            semantic_conf = float(column.get("semantic_type_confidence") or 0.0)
            if physical_dtype == "datetime":
                return ["physical_dtype == datetime"]
            if semantic_type in {"date", "datetime", "timestamp"} and semantic_conf > 0.80:
                return [
                    f"semantic_type == {semantic_type}",
                    f"semantic_type_confidence == {semantic_conf:.2f}",
                ]
            return []
        if role == "DERIVED_NUMERIC":
            if derived and float(derived.get("r_squared") or 0.0) > 0.99 and len(derived.get("sources") or []) >= 3:
                return [
                    f"linear_combo_r_squared == {float(derived.get('r_squared') or 0.0):.3f}",
                    f"source_count == {len(derived.get('sources') or [])}",
                ]
            return []
        if role == "PROBABILITY_SCORE":
            if probability_confirmed:
                return [
                    "semantic_type == probability_score",
                    "distribution_confirms_unit_interval",
                ]
            return []
        if role == "NUMERIC_MEASURE":
            if (
                semantic_type in {"numeric_measure", "decimal_string"}
                and negative_rate == 0.0
                and not probability_confirmed
            ):
                return [
                    f"semantic_type == {semantic_type}",
                    "negative_rate == 0",
                    "not probability_score",
                ]
            return []
        if role == "SIGNED_NUMERIC":
            if semantic_type == "signed_numeric" and negative_rate > 0.0:
                return [
                    "semantic_type == signed_numeric",
                    f"negative_rate == {negative_rate:.3f}",
                ]
            return []
        if role == "GEO_COORDINATE_LAT":
            if semantic_type == "latitude" and ("lat" in tokens or "latitude" in tokens):
                return ["semantic_type == latitude", "name matches lat heuristic"]
            return []
        if role == "GEO_COORDINATE_LON":
            if semantic_type == "longitude" and ({"lon", "lng", "longitude"} & tokens):
                return ["semantic_type == longitude", "name matches lon heuristic"]
            return []
        if role == "CATEGORICAL_STATUS":
            if (
                semantic_type in {"low_cardinality_categorical", "categorical"}
                and int(column.get("distinct_count") or 0) <= 50
            ):
                return [
                    f"semantic_type == {semantic_type}",
                    f"distinct_count == {int(column.get('distinct_count') or 0)}",
                    f"distinct_ratio == {distinct_ratio:.4f}",
                ]
            return []
        if role == "CODE_STANDARD":
            if semantic_type in {"currency_code", "country_code"} and pattern_rate >= 0.90:
                return [
                    f"semantic_type == {semantic_type}",
                    f"iso_overlap == {pattern_rate:.2f}",
                ]
            return []
        if role == "BOOLEAN":
            if physical_dtype == "bool" or semantic_type == "boolean":
                return ["physical or semantic boolean"]
            return []
        if role == "FORMATTED_STRING":
            if physical_dtype == "string" and pattern_rate > 0.80 and semantic_type in _FORMATTED_TYPES:
                return [
                    f"pattern_match == {pattern_name or semantic_type}",
                    f"pattern_match_rate == {pattern_rate:.2f}",
                ]
            return []
        if role == "IDENTIFIER_STRING":
            if (
                semantic_type == "identifier"
                and physical_dtype == "string"
                and distinct_ratio > 0.95
                and pattern_rate <= 0.80
            ):
                return [
                    "semantic_type == identifier",
                    f"distinct_ratio == {distinct_ratio:.3f}",
                    "no known pattern match",
                ]
            return []
        if role == "URL_LINK":
            if semantic_type == "url":
                return ["semantic_type == url"]
            return []
        if role == "FREE_TEXT":
            if semantic_type == "free_text":
                return ["semantic_type == free_text"]
            return []
        return []


def load_manifest(run_dir: Path) -> dict[str, Any] | None:
    """Return the column role manifest of a run, or None if stage 3 has not run."""
    path = run_dir / _OUTPUT_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text())


__all__ = ["ColumnRoleClassifier", "load_manifest"]
