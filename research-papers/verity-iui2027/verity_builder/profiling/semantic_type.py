# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 1.5 — Semantic type inference and profiling-pack sealing.

Infers a semantic type for each column using a deterministic priority chain:
pattern matching, cardinality heuristics, name heuristics, distributional shape,
and finally an unknown fallback. Results are merged into the existing structural
column entries in 01_profiling_pack.json.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dateutil import parser as date_parser

from verity_builder.core.artifacts import ArtifactConflict, ArtifactRepository
from verity_builder.core.determinism import GlobalSeed

_SCHEMA_VERSION = "profiling_pack/1.0"
_SEAL_SCHEMA_VERSION = "profiling_pack_seal/1.0"
_SEMANTIC_SCHEMA_VERSION = "semantic_type/1.0"
_PATTERN_THRESHOLD = 0.95
_SAMPLE_SIZE = 500

_SEMANTIC_TYPES = (
    "date",
    "datetime",
    "timestamp",
    "email",
    "url",
    "uuid",
    "integer_string",
    "decimal_string",
    "currency_code",
    "country_code",
    "postal_code",
    "phone",
    "low_cardinality_categorical",
    "categorical",
    "identifier",
    "boolean",
    "numeric_measure",
    "signed_numeric",
    "free_text",
    "probability_score",
    "latitude",
    "longitude",
    "unknown",
)

_NAME_TOKEN_SPLIT_RE = re.compile(r"(?<!^)(?=[A-Z])|[_\-\s]+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATETIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+\-]\d{2}:?\d{2})?")
_EMAIL_RE = re.compile(r"[\w.\-+]+@[\w\-]+(?:\.[\w\-]+)+")
_URL_RE = re.compile(r"https?://[^\s]+")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_INTEGER_STRING_RE = re.compile(r"-?\d+")
_DECIMAL_STRING_RE = re.compile(r"-?\d+\.\d+")
_PHONE_RE = re.compile(r"(?:\+\d{1,3})?\s?\(?\d{2,4}\)?[\s\-]?\d{2,4}[\s\-]?\d{2,4}")
_POSTAL_CODE_BANK: dict[str, re.Pattern[str]] = {
    "US": re.compile(r"\d{5}(?:-\d{4})?"),
    "UK": re.compile(r"[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}"),
    "FR": re.compile(r"\d{5}"),
    "DE": re.compile(r"\d{5}"),
    "JP": re.compile(r"\d{3}-\d{4}"),
    "CA": re.compile(r"[A-Z]\d[A-Z][ -]?\d[A-Z]\d"),
}

_IDENTIFIER_TOKENS = frozenset({"id", "key", "code", "num", "no"})
_DATE_TOKENS = frozenset({"date", "dt", "time", "ts"})
_BOOLEAN_TOKENS = frozenset({"flag", "bool"})
_MEASURE_TOKENS = frozenset({"amount", "amt", "price", "cost", "fee", "value", "notional"})
_SIGNED_TOKENS = frozenset({"balance", "delta", "diff", "pnl", "change"})
_TEXT_TOKENS = frozenset({"name", "description", "notes", "comment", "text"})
_CATEGORY_TOKENS = frozenset({"status", "state", "type", "category", "class", "level"})
_EMAIL_TOKENS = frozenset({"email", "mail"})
_URL_TOKENS = frozenset({"url", "link", "href"})
_LAT_TOKENS = frozenset({"lat", "latitude"})
_LON_TOKENS = frozenset({"lon", "lng", "longitude"})
_PROBABILITY_TOKENS = frozenset({"prob", "probability", "score", "confidence"})
_BOOL_LIKE_VALUES = frozenset({"true", "false", "yes", "no", "y", "n", "0", "1"})


class DeterminismError(RuntimeError):
    """Raised when a run's pinned deterministic assets no longer match."""


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _data_dir() -> Path:
    return Path(__file__).with_name("data")


def _iso_data_version() -> str:
    data_dir = _data_dir()
    digest = hashlib.sha256()
    for name in ("iso4217.json", "iso3166.json"):
        digest.update((data_dir / name).read_bytes())
    return digest.hexdigest()


def _load_iso_sets() -> tuple[frozenset[str], frozenset[str]]:
    data_dir = _data_dir()
    iso4217 = frozenset(_load_json(data_dir / "iso4217.json"))
    iso3166 = frozenset(_load_json(data_dir / "iso3166.json"))
    return iso4217, iso3166


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True).encode()


def _sample_non_null_values(col: pa.ChunkedArray, seed: int, sample_size: int = _SAMPLE_SIZE) -> list[Any]:
    non_null = col.filter(pc.invert(pc.is_null(col)))  # pyright: ignore[reportAttributeAccessIssue]
    total = len(non_null)
    if total == 0:
        return []
    if total <= sample_size:
        return non_null.to_pylist()
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(total, size=sample_size, replace=False))
    return non_null.take(pa.array(indices, type=pa.int64())).to_pylist()


def _tokens_for_name(col_name: str) -> list[str]:
    parts = [p for p in _NAME_TOKEN_SPLIT_RE.split(col_name) if p]
    lowered = [p.lower() for p in parts]
    if not lowered:
        lowered = [col_name.lower()]
    return lowered


def _is_datetimeish(struct_col: dict[str, Any]) -> bool:
    physical_dtype = struct_col.get("physical_dtype")
    precision_hint = (struct_col.get("precision_hint") or "").lower()
    return physical_dtype == "datetime" or "timestamp" in precision_hint or "time" in precision_hint


def _numeric_distribution(struct_col: dict[str, Any]) -> dict[str, Any]:
    return (struct_col.get("distributional") or {}).get("numeric") or {}


def _string_distribution(struct_col: dict[str, Any]) -> dict[str, Any]:
    return (struct_col.get("distributional") or {}).get("string_shape") or {}


def _categorical_distribution(struct_col: dict[str, Any]) -> dict[str, Any]:
    return (struct_col.get("distributional") or {}).get("categorical") or {}


def _to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _value_as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _looks_like_date(value: Any) -> bool:
    text = _value_as_str(value).strip()
    if not _DATE_RE.fullmatch(text):
        return False
    try:
        date_parser.parse(text)
        return True
    except (TypeError, ValueError, OverflowError):
        return False


def _postal_match(value: Any) -> bool:
    text = _value_as_str(value).strip().upper()
    return any(regex.fullmatch(text) is not None for regex in _POSTAL_CODE_BANK.values())


def _uppercase_code_membership(value: Any, expected_lengths: set[int], allowed: frozenset[str]) -> bool:
    text = _value_as_str(value).strip().upper()
    return len(text) in expected_lengths and text.isalpha() and text in allowed


def _numeric_in_range(value: Any, lower: float, upper: float) -> bool:
    number = _to_float(value)
    if number is None:
        return False
    return lower <= number <= upper


def _pattern_candidates(
    values: list[Any],
    col_name: str,
    struct_col: dict[str, Any],
    iso4217: frozenset[str],
    iso3166: frozenset[str],
) -> list[dict[str, Any]]:
    if not values:
        return []

    tokens = set(_tokens_for_name(col_name))
    physical_dtype = struct_col.get("physical_dtype")
    string_like = physical_dtype in {"string", "mixed"}

    named_patterns: list[tuple[str, Any]] = []
    if string_like:
        named_patterns.extend(
            [
                ("date", _looks_like_date),
                ("datetime", lambda v: _DATETIME_RE.fullmatch(_value_as_str(v).strip()) is not None),
                ("email", lambda v: _EMAIL_RE.fullmatch(_value_as_str(v).strip()) is not None),
                ("url", lambda v: _URL_RE.fullmatch(_value_as_str(v).strip()) is not None),
                ("uuid", lambda v: _UUID_RE.fullmatch(_value_as_str(v).strip()) is not None),
                ("integer_string", lambda v: _INTEGER_STRING_RE.fullmatch(_value_as_str(v).strip()) is not None),
                ("decimal_string", lambda v: _DECIMAL_STRING_RE.fullmatch(_value_as_str(v).strip()) is not None),
                ("currency_code", lambda v: _uppercase_code_membership(v, {3}, iso4217)),
                ("country_code", lambda v: _uppercase_code_membership(v, {2, 3}, iso3166)),
                ("postal_code", _postal_match),
                ("phone", lambda v: _PHONE_RE.fullmatch(_value_as_str(v).strip()) is not None),
            ]
        )

    named_patterns.extend(
        [
            (
                "latitude",
                lambda v: bool(tokens & _LAT_TOKENS) and _numeric_in_range(v, -90.0, 90.0),
            ),
            (
                "longitude",
                lambda v: bool(tokens & _LON_TOKENS) and _numeric_in_range(v, -180.0, 180.0),
            ),
        ]
    )

    sample_size = len(values)
    candidates: list[dict[str, Any]] = []
    for name, predicate in named_patterns:
        matches = sum(1 for value in values if predicate(value))
        rate = matches / sample_size if sample_size else 0.0
        candidates.append(
            {
                "type": name,
                "priority": "pattern",
                "match_rate": rate,
                "sample_size": sample_size,
                "details": {
                    "name": name,
                    "match_rate": rate,
                    "sample_size": sample_size,
                },
            }
        )
    candidates.sort(key=lambda item: (-item["match_rate"], list(_SEMANTIC_TYPES).index(item["type"])))
    return candidates


def _cardinality_heuristic(struct_col: dict[str, Any]) -> dict[str, Any] | None:
    row_count = int(struct_col.get("row_count") or 0)
    if row_count <= 0:
        return None

    distinct_count = int(struct_col.get("distinct_count") or 0)
    null_rate = float(struct_col.get("null_rate") or 0.0)
    ratio = distinct_count / row_count

    if distinct_count == row_count and null_rate == 0.0:
        return {
            "type": "identifier",
            "priority": "cardinality",
            "details": {
                "rule": "distinct_equals_row_count_and_no_nulls",
                "distinct_count": distinct_count,
                "rate": ratio,
            },
        }
    if ratio < 0.01 and distinct_count <= 50:
        return {
            "type": "low_cardinality_categorical",
            "priority": "cardinality",
            "details": {
                "rule": "distinct_ratio_lt_0.01_and_distinct_le_50",
                "distinct_count": distinct_count,
                "rate": ratio,
            },
        }
    if ratio < 0.05:
        return {
            "type": "categorical",
            "priority": "cardinality",
            "details": {
                "rule": "distinct_ratio_lt_0.05",
                "distinct_count": distinct_count,
                "rate": ratio,
            },
        }
    return None


def _name_heuristic(col_name: str, struct_col: dict[str, Any]) -> dict[str, Any] | None:
    tokens = _tokens_for_name(col_name)
    token_set = set(tokens)
    lower_name = col_name.lower()

    checks: list[tuple[frozenset[str], str]] = [
        (_IDENTIFIER_TOKENS, "identifier"),
        (_BOOLEAN_TOKENS, "boolean"),
        (_MEASURE_TOKENS, "numeric_measure"),
        (_SIGNED_TOKENS, "signed_numeric"),
        (_TEXT_TOKENS, "free_text"),
        (_CATEGORY_TOKENS, "low_cardinality_categorical"),
        (_EMAIL_TOKENS, "email"),
        (_URL_TOKENS, "url"),
        (_LAT_TOKENS, "latitude"),
        (_LON_TOKENS, "longitude"),
    ]

    if token_set & _DATE_TOKENS:
        semantic_type = "datetime" if _is_datetimeish(struct_col) else "date"
        token = sorted(token_set & _DATE_TOKENS)[0]
        return {
            "type": semantic_type,
            "priority": "name",
            "details": {"token": token, "regex": token},
        }

    if lower_name.startswith("is_") or lower_name.startswith("has_"):
        token = "is_" if lower_name.startswith("is_") else "has_"
        return {
            "type": "boolean",
            "priority": "name",
            "details": {"token": token, "regex": token},
        }

    if token_set & _PROBABILITY_TOKENS:
        token = sorted(token_set & _PROBABILITY_TOKENS)[0]
        return {
            "type": "probability_score",
            "priority": "name",
            "details": {"token": token, "regex": token},
        }

    for candidates, semantic_type in checks:
        overlap = sorted(token_set & candidates)
        if overlap:
            token = overlap[0]
            return {
                "type": semantic_type,
                "priority": "name",
                "details": {"token": token, "regex": token},
            }
    return None


def _bool_like_categorical(struct_col: dict[str, Any]) -> bool:
    categorical = _categorical_distribution(struct_col)
    top_k = categorical.get("top_k") or []
    if not top_k:
        return False
    values = {_value_as_str(item.get("value")).strip().lower() for item in top_k if item.get("value") is not None}
    return bool(values) and values <= _BOOL_LIKE_VALUES


def _distribution_heuristic(struct_col: dict[str, Any]) -> dict[str, Any] | None:
    physical_dtype = struct_col.get("physical_dtype")
    numeric = _numeric_distribution(struct_col)
    if numeric:
        p1 = _to_float(numeric.get("p1"))
        p50 = _to_float(numeric.get("p50"))
        p99 = _to_float(numeric.get("p99"))
        negative_rate = _to_float(numeric.get("negative_rate")) or 0.0

        if p1 is not None and p50 is not None and p99 is not None and p1 >= 0.0 and p99 <= 1.0 and 0.0 <= p50 <= 1.0:
            return {
                "type": "probability_score",
                "priority": "distribution",
                "details": {
                    "rule": "numeric_in_unit_interval",
                    "details": {"p1": p1, "p50": p50, "p99": p99},
                },
            }
        if negative_rate > 0.0:
            return {
                "type": "signed_numeric",
                "priority": "distribution",
                "details": {
                    "rule": "numeric_negative_rate_positive",
                    "details": {"negative_rate": negative_rate},
                },
            }
        return {
            "type": "numeric_measure",
            "priority": "distribution",
            "details": {
                "rule": "numeric_default",
                "details": {"negative_rate": negative_rate},
            },
        }

    if physical_dtype == "string":
        string_shape = _string_distribution(struct_col)
        avg_length = _to_float(string_shape.get("avg_length"))
        row_count = int(struct_col.get("row_count") or 0)
        distinct_count = int(struct_col.get("distinct_count") or 0)
        distinct_rate = distinct_count / row_count if row_count else 0.0
        if avg_length is not None and avg_length > 30.0 and distinct_rate > 0.5:
            return {
                "type": "free_text",
                "priority": "distribution",
                "details": {
                    "rule": "long_high_cardinality_string",
                    "details": {"avg_length": avg_length, "distinct_rate": distinct_rate},
                },
            }

    if physical_dtype == "bool" or _bool_like_categorical(struct_col):
        return {
            "type": "boolean",
            "priority": "distribution",
            "details": {
                "rule": "boolean_like_categorical",
                "details": {},
            },
        }

    return None


def _base_confidence(winner: dict[str, Any]) -> float:
    priority = winner["priority"]
    if priority == "pattern":
        return min(1.0, 0.5 + 0.5 * float(winner["match_rate"]))
    if priority == "cardinality":
        return 0.8
    if priority == "name":
        return 0.6
    if priority == "distribution":
        return 0.7
    return 0.4


def _evidence_payload(
    winner_priority: str,
    pattern: dict[str, Any] | None,
    cardinality: dict[str, Any] | None,
    name: dict[str, Any] | None,
    distribution: dict[str, Any] | None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {"priority_winner": winner_priority}
    if pattern is not None:
        evidence["pattern_match"] = pattern["details"]
    if cardinality is not None:
        evidence["cardinality_match"] = cardinality["details"]
    if name is not None:
        evidence["name_match"] = name["details"]
    if distribution is not None:
        evidence["distribution_match"] = distribution["details"]
    return evidence


def _infer_column(
    col_name: str,
    col: pa.ChunkedArray,
    struct_col: dict[str, Any],
    seed: GlobalSeed,
    iso4217: frozenset[str],
    iso3166: frozenset[str],
) -> tuple[str, float, dict[str, Any]]:
    row_count = int(struct_col.get("row_count") or 0)
    null_count = int(struct_col.get("null_count") or 0)
    if row_count > 0 and null_count == row_count:
        return (
            "unknown",
            0.0,
            {"priority_winner": "fallback"},
        )

    sample_seed = seed.derive(f"semantic_sample:{col_name}")
    sample_values = _sample_non_null_values(col, sample_seed)
    pattern_candidates = _pattern_candidates(sample_values, col_name, struct_col, iso4217, iso3166)
    best_pattern = pattern_candidates[0] if pattern_candidates else None
    pattern_winner = best_pattern if best_pattern and best_pattern["match_rate"] >= _PATTERN_THRESHOLD else None
    cardinality = _cardinality_heuristic(struct_col)
    name = _name_heuristic(col_name, struct_col)
    distribution = _distribution_heuristic(struct_col)

    winner: dict[str, Any]
    confidence: float

    if pattern_winner is not None:
        winner = pattern_winner
        confidence = _base_confidence(winner)
    elif cardinality is not None:
        winner = cardinality
        confidence = _base_confidence(winner)
    elif name is not None:
        if distribution is not None and distribution["type"] != name["type"]:
            winner = distribution
            confidence = max(0.5, _base_confidence(winner) - 0.2)
        else:
            winner = name
            confidence = _base_confidence(winner)
    elif distribution is not None:
        winner = distribution
        confidence = _base_confidence(winner)
    else:
        winner = {"type": "unknown", "priority": "fallback", "details": {}}
        confidence = 0.4

    corroborating = [
        evidence
        for evidence in (pattern_winner, cardinality, name, distribution)
        if evidence is not None and evidence is not winner and evidence["type"] == winner["type"]
    ]
    if corroborating:
        confidence = min(1.0, confidence + 0.1)

    evidence = _evidence_payload(
        winner_priority=winner["priority"],
        pattern=best_pattern if best_pattern and best_pattern["match_rate"] > 0.0 else None,
        cardinality=cardinality,
        name=name,
        distribution=distribution,
    )
    return winner["type"], confidence, evidence


class SemanticTypeInferrer:
    """Infer semantic types for every column in a run and optionally seal the pack."""

    def __init__(self, repo: ArtifactRepository, seed: GlobalSeed | int = 42) -> None:
        """Create the inferrer.

        Args:
            repo: Artefact registry of the runs.
            seed: Run seed, or a derived seed object.
        """
        self._repo = repo
        self._seed = seed if isinstance(seed, GlobalSeed) else GlobalSeed(seed)
        self._iso4217, self._iso3166 = _load_iso_sets()
        self._iso_data_version = _iso_data_version()

    def infer_run(self, run_id: str) -> None:
        """Infer a semantic type for every column of a run and write it into the profiling pack.

        Raises:
            FileNotFoundError: If the profiling pack is missing.
        """
        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(f"Profiling pack not found at {pack_path}. Run the structural profiler first.")

        pack = json.loads(pack_path.read_text())
        pipeline_metadata = pack.setdefault("pipeline_metadata", {})
        pinned_version = pipeline_metadata.get("iso_data_version")
        if pinned_version is not None and pinned_version != self._iso_data_version:
            raise DeterminismError(
                "Bundled ISO lookup data changed for this run. "
                f"Pack pins {pinned_version[:8]}, current data is {self._iso_data_version[:8]}."
            )
        pipeline_metadata["iso_data_version"] = self._iso_data_version
        pipeline_metadata["semantic_type_schema_version"] = _SEMANTIC_SCHEMA_VERSION
        pipeline_metadata.setdefault("profiling_pack_sealed", False)

        for table_id, table_data in sorted(pack.get("tables", {}).items()):
            parquet_path = run_dir / "00_tables" / f"{table_id}.parquet"
            arrow_table = pq.read_table(parquet_path)
            structural = table_data.get("structural") or {}
            columns = structural.get("columns") or {}

            for col_name in sorted(arrow_table.schema.names):
                struct_col = columns.get(col_name)
                if struct_col is None:
                    continue
                semantic_type, confidence, evidence = _infer_column(
                    col_name=col_name,
                    col=arrow_table.column(col_name),
                    struct_col=struct_col,
                    seed=self._seed,
                    iso4217=self._iso4217,
                    iso3166=self._iso3166,
                )
                struct_col["inferred_semantic_type"] = semantic_type
                struct_col["semantic_type_confidence"] = confidence
                struct_col["semantic_type_evidence"] = evidence

        pack_path.write_bytes(_canonical_json_bytes(pack))

    def seal_run(self, run_id: str) -> str:
        """Seal the profiling pack of a run and return its digest.

        Raises:
            FileNotFoundError: If the profiling pack is missing.
        """
        run_dir = self._repo._root / run_id
        pack_path = run_dir / "01_profiling_pack.json"
        if not pack_path.exists():
            raise FileNotFoundError(f"Profiling pack not found at {pack_path}. Run semantic type inference first.")

        pack = json.loads(pack_path.read_text())
        pipeline_metadata = pack.setdefault("pipeline_metadata", {})
        temp_pack = copy.deepcopy(pack)
        temp_meta = temp_pack.setdefault("pipeline_metadata", {})
        temp_meta["profiling_pack_sealed"] = True
        temp_meta.pop("profiling_pack_final_hash", None)
        # Transient "re-seal required" marker (set when Stage 1.4 rewrites a
        # sealed pack) is not sealed content — exclude it from the hash so a
        # deterministic re-seal reproduces the prior hash instead of conflicting.
        temp_meta.pop("profiling_pack_reseal_required", None)
        temp_meta.setdefault("iso_data_version", self._iso_data_version)
        temp_meta.setdefault("semantic_type_schema_version", _SEMANTIC_SCHEMA_VERSION)

        final_hash = hashlib.sha256(_canonical_json_bytes(temp_pack)).hexdigest()
        self._repo.put(
            run_id=run_id,
            stage="stage1",
            name="profiling_pack_seal",
            payload=f"{final_hash}\n".encode(),
            schema_version=_SEAL_SCHEMA_VERSION,
        )

        pipeline_metadata["profiling_pack_sealed"] = True
        pipeline_metadata["profiling_pack_final_hash"] = final_hash
        pipeline_metadata.pop("profiling_pack_reseal_required", None)
        pipeline_metadata.setdefault("iso_data_version", self._iso_data_version)
        pipeline_metadata.setdefault("semantic_type_schema_version", _SEMANTIC_SCHEMA_VERSION)
        pack_path.write_bytes(_canonical_json_bytes(pack))
        return final_hash


__all__ = [
    "ArtifactConflict",
    "DeterminismError",
    "SemanticTypeInferrer",
]
