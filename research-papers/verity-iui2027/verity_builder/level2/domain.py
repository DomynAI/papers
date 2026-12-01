# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: LLM domain inference (LLM first, optional human correction).

Infer the dataset's domain *fingerprint* — domain_tag, confidence, semantic-type
composition, temporal patterns, column-name tokens — purely from evidence
(column names + distinct-value samples) via a single injected-LLM call. The LLM
*always detects first*: inferring the domain from the schema alone, without
human input, is the point of this step.

A reviewer may then optionally **correct a wrong domain** and attach free-text
**notes about the data** (``domain_override`` / ``human_notes``). The correction
is applied *on top of* the LLM guess via :func:`apply_human_inputs`: the human
label becomes authoritative (``domain_tag``, confidence 1.0, ``human_override``
True) while the original LLM guess is preserved under ``evidence.llm_domain_tag``.
This keeps a wrong machine-inferred domain from propagating into the contextual
rules or the regenerated streams, without losing the auto-inference signal.

``mask_domain=True`` short-circuits to a neutral fingerprint and makes **no** LLM
call. It is the "no domain" arm of the domain-inference ablation, reached without
any other code path differing.

Determinism: deterministic *given a fixed LLM response*. All non-LLM components
are pure functions of the profiling pack; the prompt is byte-stable (alphabetical column order, top-K-by-frequency value
sampling — never random), so the same table yields the same prompt → the same
recorded-adapter cache key → the same response.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from verity_builder.level2.schemas import DomainFingerprint, Level2Config, LLMAdapter

logger = logging.getLogger(__name__)

_MAX_TOKENS = 1024


def infer_domain(
    profiling_pack: dict,
    table_id: str,
    llm: LLMAdapter,
    config: Level2Config,
    *,
    mask_domain: bool = False,
    domain_override: str | None = None,
    human_notes: str | None = None,
) -> DomainFingerprint:
    """Infer a ``DomainFingerprint`` from column names and distinct-value samples with one LLM call.

    Returns a neutral fingerprint, without calling the LLM, when ``mask_domain`` is True
    (the "no domain" ablation arm).

    ``domain_override`` / ``human_notes`` are optional human-in-the-loop inputs
    applied after the LLM detection via :func:`apply_human_inputs` — the LLM still
    runs (and its guess is kept for provenance), but the human label wins.
    """
    columns_profile = _columns_profile(profiling_pack, table_id)

    if mask_domain:
        return _neutral_fingerprint(columns_profile)

    col_names = sorted(columns_profile)
    tokens = _tokenize_column_names(col_names)
    distinct_map = {}
    for col in col_names:
        samples = _distinct_samples(columns_profile[col], config.domain_distinct_max)
        if samples:
            distinct_map[col] = samples
    sem_dist = _semantic_type_distribution(columns_profile)
    temporal = _temporal_patterns(columns_profile)

    prompt = _build_prompt(tokens, distinct_map, sem_dist, temporal, table_id)
    text = llm.complete(
        prompt,
        model=config.oracle_model,
        temperature=config.temperature,
        reasoning=config.oracle_reasoning_mode,
        max_tokens=int(getattr(config, "oracle_max_tokens", _MAX_TOKENS) or _MAX_TOKENS),
    )
    parsed = _parse_response(text)

    domain_tag = str(parsed.get("domain_tag", "general") or "general")
    confidence = _clamp01(parsed.get("confidence", 0.0))

    fingerprint = DomainFingerprint(
        domain_tag=domain_tag,
        confidence=confidence,
        semantic_type_distribution=sem_dist,
        temporal_patterns=temporal,
        column_name_tokens=tokens,
        evidence={
            "distinct_samples_sent": distinct_map,
            "prompt_hash": _fingerprint_hash(tokens, distinct_map, sem_dist, temporal),
            "raw_llm_json": parsed,
            "masked": False,
        },
    )
    return apply_human_inputs(fingerprint, domain_override=domain_override, human_notes=human_notes)


def apply_human_inputs(
    fingerprint: DomainFingerprint,
    *,
    domain_override: str | None = None,
    human_notes: str | None = None,
) -> DomainFingerprint:
    """Layer optional human corrections on top of an inferred fingerprint.

    A non-empty ``domain_override`` replaces a wrong machine-inferred ``domain_tag``
    (confidence pinned to 1.0, ``human_override`` set, original LLM guess preserved
    in ``evidence.llm_domain_tag``). ``human_notes`` is stored verbatim. Both inputs
    are optional and idempotent — re-applying the same inputs yields the same
    fingerprint, so the engine can safely call this over a cached fingerprint.
    """
    override = (domain_override or "").strip()
    notes = (human_notes or "").strip()
    if not override and not notes:
        return fingerprint

    evidence = dict(fingerprint.evidence or {})
    new_tag = fingerprint.domain_tag
    new_conf = fingerprint.confidence
    new_override = bool(fingerprint.human_override)
    if override and override != fingerprint.domain_tag:
        evidence.setdefault("llm_domain_tag", fingerprint.domain_tag)
        evidence["llm_confidence"] = fingerprint.confidence
        new_tag = override
        new_conf = 1.0
        new_override = True
    elif override:
        # Human confirmed the LLM's guess verbatim — record the confirmation.
        new_override = True

    return fingerprint.model_copy(
        update={
            "domain_tag": new_tag,
            "confidence": new_conf,
            "human_override": new_override,
            "human_notes": notes or fingerprint.human_notes,
            "evidence": evidence,
        }
    )


def _columns_profile(profiling_pack: dict, table_id: str) -> dict:
    table = (profiling_pack.get("tables", {}) or {}).get(table_id, {}) or {}
    return (table.get("structural", {}) or {}).get("columns", {}) or {}


_BOUNDARY_RES = (
    re.compile(r"(?<=[a-z0-9])(?=[A-Z])"),  # camelCase boundary
    re.compile(r"(?<=[A-Za-z])(?=[0-9])"),  # letter -> digit
    re.compile(r"(?<=[0-9])(?=[A-Za-z])"),  # digit -> letter
)


def _tokenize_column_names(columns: list[str]) -> dict:
    """Map each column to its lower-case name tokens.

    Splits snake_case, camelCase and digit/letter boundaries, and drops empty tokens.
    """
    out: dict[str, list[str]] = {}
    for col in columns:
        text = re.sub(r"[^0-9A-Za-z]+", " ", col)
        for rx in _BOUNDARY_RES:
            text = rx.sub(" ", text)
        out[col] = [tok.lower() for tok in text.split() if tok]
    return out


def _distinct_samples(col_profile: dict, distinct_max: int) -> list:
    """Return all distinct values when ``distinct_count <= distinct_max``, else the top-K most frequent.

    Returning every value when there are few gives the strongest enum signal.
    High-cardinality numerics degrade to a {min, p5, p50, p95, max} summary so the value flood never blows the budget.
    """
    if col_profile.get("null_rate") == 1.0:
        return []

    distributional = col_profile.get("distributional", {}) or {}
    categorical = distributional.get("categorical") or {}
    top_k = categorical.get("top_k") or []
    distinct_count = col_profile.get("distinct_count")

    if top_k:
        values = [item.get("value") for item in top_k]
        if distinct_count is not None and distinct_count <= distinct_max:
            return values[:distinct_count]
        return values[:distinct_max]

    numeric = distributional.get("numeric") or {}
    if any(numeric.get(k) is not None for k in ("min", "max", "p50")):
        return [f"{k}={numeric.get(k)}" for k in ("min", "p5", "p50", "p95", "max") if numeric.get(k) is not None]
    return []


def _semantic_type_distribution(columns_profile: dict) -> dict:
    """Fraction of columns per inferred_semantic_type (unweighted count)."""
    types = [p.get("inferred_semantic_type") for p in columns_profile.values() if p.get("inferred_semantic_type")]
    if not types:
        return {}
    total = len(types)
    return {t: types.count(t) / total for t in sorted(set(types))}


def _temporal_patterns(columns_profile: dict) -> list[str]:
    """One string per datetime column carrying a temporal sub-profile."""
    out: list[str] = []
    for col in sorted(columns_profile):
        temporal = columns_profile[col].get("temporal")
        if not temporal:
            continue
        freq = temporal.get("frequency_hypothesis")
        mono = temporal.get("monotonicity")
        if freq:
            piece = f"`{col}`: {freq}"
            if mono and mono != "neither":
                piece += f", monotonic {mono}"
            out.append(piece)
    return out


def _build_prompt(tokens: dict, distinct_map: dict, sem_dist: dict, temporal: list[str], table_id: str) -> str:
    lines = [
        "You are inferring the business/scientific DOMAIN of a dataset from its "
        "schema evidence alone. Infer the domain from the evidence only; do NOT "
        "assume a domain not supported by the columns.",
        "",
        f"Table: {table_id}",
        "",
        "Column name tokens (snake_case split):",
    ]
    for col in sorted(tokens):
        lines.append(f"  - {col}: {tokens[col]}")

    lines += ["", "Distinct-value samples per column:"]
    for col in sorted(distinct_map):
        lines.append(f"  - {col}: {distinct_map[col]}")

    lines += ["", "Semantic-type distribution (fraction of columns):"]
    for t in sorted(sem_dist):
        lines.append(f"  - {t}: {sem_dist[t]:.3f}")

    lines += ["", "Temporal patterns:"]
    for tp in temporal:
        lines.append(f"  - {tp}")

    lines += [
        "",
        "Respond with JSON only, no prose before or after, in this shape:",
        '{"domain_tag": "<short domain label>", '
        '"confidence": <float 0..1>, '
        '"semantic_type_composition": {"<column or type>": "<type>"}, '
        '"rationale": "<one sentence>"}',
    ]
    return "\n".join(lines)


def _parse_response(text: str) -> dict:
    text = (text or "").strip()
    # strip <think> blocks some reasoning models emit before the JSON
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass

    tag = _line_value(text, "domain_tag") or _line_value(text, "domain")
    conf = _line_value(text, "confidence")
    if tag is not None:
        result: dict = {"domain_tag": tag}
        if conf is not None:
            try:
                result["confidence"] = float(conf)
            except ValueError:
                pass
        return result

    logger.info("infer_domain: response parse failed; degrading to general/0.0")
    return {"domain_tag": "general", "confidence": 0.0, "parse_failed": True}


def _line_value(text: str, key: str) -> str | None:
    m = re.search(rf"{re.escape(key)}\s*[:=]\s*\"?([^\"\n,}}]+)", text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else None


# Neutral fingerprint for the no-domain ablation (mask_domain=True).
def _neutral_fingerprint(columns_profile: dict) -> DomainFingerprint:
    return DomainFingerprint(
        domain_tag="",
        confidence=0.0,
        semantic_type_distribution=_semantic_type_distribution(columns_profile),
        temporal_patterns=[],
        column_name_tokens={},
        evidence={
            "distinct_samples_sent": {},
            "prompt_hash": None,
            "raw_llm_json": None,
            "masked": True,
        },
    )


def _fingerprint_hash(tokens: dict, distinct_map: dict, sem_dist: dict, temporal: list[str]) -> str:
    payload = json.dumps(
        {"tokens": tokens, "distinct": distinct_map, "sem": sem_dist, "temporal": temporal},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _clamp01(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))
