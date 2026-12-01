# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: rule typing, ranking and catalog writing."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np

from verity_builder.core.artifacts import ArtifactConflict, ArtifactRepository
from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.level2 import taxonomy
from verity_builder.level2.consistency import ConsistencyResult
from verity_builder.level2.dpp import _embed_l0_rules
from verity_builder.level2.schemas import (
    ARTEFACT_L2_META,
    ARTEFACT_RULE_CATALOG_L2,
    ARTEFACT_RULE_CATALOG_L2_CONJECTURED,
    Level2Config,
    Level2Rule,
    Signal,
)

RuleType = Literal["HARD_CONSTRAINT", "SOFT_EXPECTATION", "DOMAIN_ANOMALY_FLAG", "CONJECTURED"]

_PRIMARY_TIERS: tuple[RuleType, ...] = (
    "HARD_CONSTRAINT",
    "SOFT_EXPECTATION",
    "DOMAIN_ANOMALY_FLAG",
)

_TIER_ORDER: dict[RuleType, int] = {
    "HARD_CONSTRAINT": 0,
    "SOFT_EXPECTATION": 1,
    "DOMAIN_ANOMALY_FLAG": 2,
    "CONJECTURED": 3,
}

_PRIMARY_SCHEMA_VERSION = "rule_catalog_L2/1.2"
_CONJECTURED_SCHEMA_VERSION = "rule_catalog_L2_conjectured/1.0"
_META_SCHEMA_VERSION = "l2_meta/1.0"


def final_score(conf: float, interest: float, config: Level2Config) -> float:
    """Alpha-confidence + beta-interest score."""
    return _clip01(config.alpha * float(conf) + config.beta * float(interest))


def classify_rule(
    *,
    conf: float,
    interest: float,
    signal: Signal,
    n_causal_runs: int,
    range_correction: bool,
    config: Level2Config,
    vacuity: str = "fires_normally",
    causal_agreement: float = 1.0,
) -> RuleType:
    """Classify a rule using a fixed priority order of conditions.

    The final ``interest > interest_conjecture and conf < conf_soft_low`` clause is
    the "novel but unstable" case of the rule-type table and is **subsumed** by the
    preceding ``conf < conf_soft_low`` clause (any rule reaching it has already
    returned ``CONJECTURED``). It is kept so the code reads like the table; it has
    no independent effect on output.

    ``vacuity`` and ``causal_agreement`` gate the HARD branch. The defaults
    (``fires_normally``, ``1.0``) never block it, so a caller with no vacuity or
    causal signal gets the classification of the other conditions alone.
    """
    support_rate = _support_rate(signal)
    exact_fd = _is_exact_fd(signal)
    exact_l0_range = _is_exact_l0_range(signal)
    family = str(signal.signal_type).upper()

    non_vacuous = vacuity == "fires_normally"
    causal_ok = causal_agreement >= float(getattr(config, "causal_agreement_min", 0.80))
    if (
        conf >= config.conf_hard
        and (exact_fd or exact_l0_range)
        and n_causal_runs >= config.causal_min_runs
        and non_vacuous
        and causal_ok
    ):
        return "HARD_CONSTRAINT"
    if conf >= config.conf_anomaly and range_correction:
        return "DOMAIN_ANOMALY_FLAG"
    if (config.conf_soft_low <= conf < config.conf_hard) or (family in {"AFD", "DC"} and 0.95 <= support_rate < 0.99):
        return "SOFT_EXPECTATION"
    if conf < config.conf_soft_low:
        return "CONJECTURED"
    # Subsumed by the clause above (see docstring); kept so the code reads like the table.
    if interest > config.interest_conjecture and conf < config.conf_soft_low:
        return "CONJECTURED"
    return "SOFT_EXPECTATION"


def _rule_field(rule: Any, name: str) -> Any:
    """Read ``name`` from a Level2Rule (pydantic model) or a plain dict.

    Must not call ``.get`` on a model: pydantic models have no ``.get``, so a
    ``getattr(...) or rule.get(...)`` chain crashes whenever the attribute is
    present but falsy (e.g. an empty ``natural_language``).
    """
    if isinstance(rule, dict):
        return rule.get(name)
    return getattr(rule, name, None)


def l0_redundancy(rule: Any, l0_catalog: dict, *, embedder: Any, l0_embeddings: np.ndarray | None = None) -> float:
    """Maximum cosine similarity to any L0 rule natural-language embedding."""
    if not (l0_catalog.get("rules") or []):
        return 0.0
    if l0_embeddings is None:
        l0_embeddings, _ = _embed_l0_rules(l0_catalog, embedder=embedder)
    if l0_embeddings.size == 0:
        return 0.0

    text = str(_rule_field(rule, "natural_language") or _rule_field(rule, "formal_predicate") or "")
    embedding = np.asarray(embedder.encode([text], convert_to_numpy=True), dtype=np.float64)
    if embedding.ndim == 1:
        embedding = embedding.reshape(1, -1)
    embedding = _unit_normalise(embedding)
    return _clip01(float(np.max(embedding @ l0_embeddings.T)))


def rank_score(rule: Level2Rule, l0_catalog: dict, *, embedder: Any, l0_embeddings: np.ndarray | None = None) -> float:
    """Final score damped by L0 redundancy."""
    redundancy = l0_redundancy(rule, l0_catalog, embedder=embedder, l0_embeddings=l0_embeddings)
    return _clip01(rule.final_score * (1.0 - redundancy))


def build_rules(
    candidates: list[ConsistencyResult],
    interestingness: dict[str, float],
    selected: Any,
    l0_catalog: dict,
    config: Level2Config,
    *,
    embedder: Any,
) -> list[Level2Rule]:
    """Assemble scored Level2Rule objects with deterministic ids."""
    del selected

    l0_embeddings, _ = _embed_l0_rules(l0_catalog, embedder=embedder)
    provisional: list[tuple[ConsistencyResult, Level2Rule]] = []
    for candidate in candidates:
        signal = candidate["signal"]
        signal_id = signal.signal_id
        interest = _clip01(float(interestingness.get(signal_id, 0.0) or 0.0))
        conf = _clip01(float(candidate.get("confidence_score", 0.0) or 0.0))
        fs = final_score(conf, interest, config)
        range_correction = _has_range_correction(candidate.get("range_assessment") or {})
        field_agree = candidate.get("field_agreement") or {}
        causal_agreement = float(field_agree.get("causal_direction") or 0.0)
        vacuity = _vacuity_of(signal)
        rtype = classify_rule(
            conf=conf,
            interest=interest,
            signal=signal,
            n_causal_runs=int(candidate.get("causal_causal_runs", 0) or 0),
            range_correction=range_correction,
            config=config,
            vacuity=vacuity,
            causal_agreement=causal_agreement,
        )
        grounded_confidence = _round_metric(_clip01(conf * causal_agreement))
        family = "RANGE_AUDIT" if rtype == "DOMAIN_ANOMALY_FLAG" else str(signal.signal_type)
        sev, sev_reason = taxonomy.severity_of(rtype)
        rule = Level2Rule(
            rule_id="",
            signal_source=str(signal.signal_type),
            l1_rule_id=_l1_rule_id(signal),
            l0_rule_id=signal.l0_rule_id,
            tab_cot_reasoning_ref=str(candidate.get("runs_ref") or f"07_l2_tab_cot/{candidate['bundle_id']}.json"),
            confidence_score=conf,
            interestingness_score=interest,
            final_score=fs,
            rank_score=0.0,
            rule_type=rtype,
            formal_predicate=str(candidate.get("formal_predicate") or candidate.get("candidate_predicate") or ""),
            natural_language=str(candidate.get("natural_language") or signal.signal_text or ""),
            domain_inferred=str(candidate.get("domain_inferred") or ""),
            domain_confidence=_clip01(float(candidate.get("domain_confidence", 0.0) or 0.0)),
            generating_model=config.oracle_model,
            n_runs=int(candidate.get("n_runs", config.n_self_consistency) or config.n_self_consistency),
            structural_agreement_rate=_clip01(float(candidate.get("structural_agreement_rate", 0.0) or 0.0)),
            l0_audit_correction=_l0_audit_correction(candidate) if rtype == "DOMAIN_ANOMALY_FLAG" else None,
            table=str(candidate.get("table") or signal.table),
            columns=list(dict.fromkeys(candidate.get("columns") or signal.columns)),
            family=family,
            severity=sev,  # pyright: ignore[reportArgumentType]
            severity_reason=sev_reason,
            display_family=taxonomy.display_family(str(signal.signal_type)),
            measured_agreement_by_step=dict(candidate.get("agreement_by_step") or {}),
            disagreement_axis=dict(candidate.get("disagreement_axis") or {}),
            grounded_confidence=grounded_confidence,
        )
        rule = rule.model_copy(
            update={
                "confidence_score": _round_metric(rule.confidence_score),
                "interestingness_score": _round_metric(rule.interestingness_score),
                "final_score": _round_metric(rule.final_score),
                "domain_confidence": _round_metric(rule.domain_confidence),
                "structural_agreement_rate": _round_metric(rule.structural_agreement_rate),
                "rank_score": _round_metric(
                    rank_score(rule, l0_catalog, embedder=embedder, l0_embeddings=l0_embeddings)
                ),
                "grounded_confidence": grounded_confidence,
            }
        )
        provisional.append((candidate, rule))

    ordered = sorted(
        provisional,
        key=lambda item: (_TIER_ORDER[item[1].rule_type], -item[1].rank_score, item[0]["signal"].signal_id),
    )
    rule_ids: dict[str, str] = {}
    for index, (candidate, rule) in enumerate(ordered, start=1):
        rule_ids[candidate["signal"].signal_id] = _rule_id(rule.table, index)

    final_rules: list[Level2Rule] = []
    for candidate, rule in provisional:
        signal_id = candidate["signal"].signal_id
        final_rules.append(rule.model_copy(update={"rule_id": rule_ids[signal_id]}))
    return final_rules


def write_catalog(rules: list[Level2Rule], run_dir: str | Path, repo: ArtifactRepository, meta: dict) -> None:
    """Write and register the primary, conjectured, and meta artefacts."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    run_id = str(meta.get("run_id") or run_path.name)

    primary_tiers = {
        tier: [rule.model_dump(mode="json") for rule in _sort_rules([rule for rule in rules if rule.rule_type == tier])]
        for tier in _PRIMARY_TIERS
    }
    conjectured = [
        rule.model_dump(mode="json")
        for rule in _sort_rules([rule for rule in rules if rule.rule_type == "CONJECTURED"])
    ]

    primary_doc = {
        "schema_version": _PRIMARY_SCHEMA_VERSION,
        "stream_kind": None,
        "pipeline_version": str(meta.get("pipeline_version") or PIPELINE_VERSION),
        "tiers": primary_tiers,
        "_meta": {
            "run_id": run_id,
            "n_rules": sum(len(items) for items in primary_tiers.values()),
        },
    }
    conjectured_doc = {
        "schema_version": _CONJECTURED_SCHEMA_VERSION,
        "stream_kind": None,
        "pipeline_version": str(meta.get("pipeline_version") or PIPELINE_VERSION),
        "rules": conjectured,
        "_meta": {
            "run_id": run_id,
            "n_rules": len(conjectured),
        },
    }
    meta_doc = _meta_doc(rules, meta)

    _write_and_register(run_path, run_id, repo, ARTEFACT_RULE_CATALOG_L2, primary_doc, _PRIMARY_SCHEMA_VERSION)
    _write_and_register(
        run_path, run_id, repo, ARTEFACT_RULE_CATALOG_L2_CONJECTURED, conjectured_doc, _CONJECTURED_SCHEMA_VERSION
    )
    _write_and_register(run_path, run_id, repo, ARTEFACT_L2_META, meta_doc, _META_SCHEMA_VERSION)


def _meta_doc(rules: list[Level2Rule], meta: dict) -> dict:
    config = meta.get("config")
    if config is None:
        config = Level2Config(oracle_model=str(meta.get("oracle_model") or Level2Config().oracle_model))
    elif isinstance(config, Level2Config):
        config = config
    else:
        config = Level2Config(**dict(config))

    type_counts = dict.fromkeys((*_PRIMARY_TIERS, "CONJECTURED"), 0)
    for rule in rules:
        type_counts[rule.rule_type] += 1

    severity_counts: dict[str, int] = {"ENFORCE": 0, "MONITOR": 0}
    for rule in rules:
        sev = str(rule.severity) if rule.severity else "MONITOR"
        if sev in severity_counts:
            severity_counts[sev] += 1

    family_counts = dict.fromkeys(("FD", "AFD", "DC", "CFD", "RANGE", "ORDERING"), 0)
    for rule in rules:
        family = str(rule.signal_source).upper()
        if family in family_counts:
            family_counts[family] += 1

    total_possible_runs = len(rules) * config.n_self_consistency
    parse_failures = int(meta.get("n_parse_failures", 0) or 0)
    parse_failure_rate = (parse_failures / total_possible_runs) if total_possible_runs else 0.0

    return {
        "oracle_model": config.oracle_model,
        "seed": int(meta.get("seed", 0) or 0),
        "pipeline_version": str(meta.get("pipeline_version") or PIPELINE_VERSION),
        "timings_s": {key: _round_metric(float(value)) for key, value in dict(meta.get("timings_s") or {}).items()},
        "parse_failure_rate": _round_metric(parse_failure_rate),
        "n_signals_in": int(meta.get("n_signals_in", len(rules)) or 0),
        "n_signals_dropped": int(meta.get("n_signals_dropped", 0) or 0),
        "domain_inferred": str(meta.get("domain_inferred") or ""),
        "domain_confidence": _round_metric(float(meta.get("domain_confidence") or 0.0)),
        "domain_human_override": bool(meta.get("domain_human_override", False)),
        "domain_human_notes": str(meta.get("domain_human_notes") or ""),
        "domain_llm_inferred": str(meta.get("domain_llm_inferred") or ""),
        "family_counts": family_counts,
        "type_counts": type_counts,
        "severity_counts": severity_counts,
        "skipped_signals": list(meta.get("skipped_signals") or []),
        "time_budget_exceeded": bool(meta.get("time_budget_exceeded", False)),
        "runs_per_bundle": dict(meta.get("runs_per_bundle") or {}),
        "config": asdict(config),
    }


def _write_and_register(
    run_dir: Path, run_id: str, repo: ArtifactRepository, name: str, payload: dict, schema_version: str
) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=False)
    (run_dir / name).write_text(raw)
    try:
        repo.put(run_id, "stage_l2", name, raw.encode(), schema_version=schema_version)
    except ArtifactConflict:
        # Level 2 is deterministic and re-runnable: re-running the same run_id with
        # legitimately changed content (e.g. updated timings in 07_l2_meta.json, or a
        # changed config knob) must update provenance, not abort the whole stage.
        repo.delete_artifact(run_id, "stage_l2", name)
        repo.put(run_id, "stage_l2", name, raw.encode(), schema_version=schema_version)


def _sort_rules(rules: list[Level2Rule]) -> list[Level2Rule]:
    return sorted(rules, key=lambda rule: (-rule.rank_score, rule.rule_id))


def _round_metric(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _support_rate(signal: Signal) -> float:
    support = getattr(signal, "support", {}) or {}
    try:
        if support.get("support_rate") is not None:
            return float(support["support_rate"])
        if support.get("g1") is not None:
            return 1.0 - float(support["g1"])
    except (TypeError, ValueError):
        return 0.0
    return 0.0


def _is_exact_fd(signal: Signal) -> bool:
    return str(signal.signal_type).upper() == "FD"


def _is_exact_l0_range(signal: Signal) -> bool:
    return str(signal.source).upper() == "L0" and str(signal.signal_type).upper() == "RANGE"


def _has_range_correction(assessment: dict) -> bool:
    corrected = assessment.get("corrected_range_if_needed")
    return corrected not in (None, "", {}, [])


def _l0_audit_correction(candidate: ConsistencyResult) -> dict | None:
    assessment = dict(candidate.get("range_assessment") or {})
    if not _has_range_correction(assessment):
        return None
    signal = candidate["signal"]
    column = signal.rhs or (signal.columns[0] if signal.columns else "")
    return {
        "column": column,
        "observed_range": assessment.get("range_assessment"),
        "corrected_range": assessment.get("corrected_range_if_needed"),
    }


def _l1_rule_id(signal: Signal) -> str | None:
    if not signal.l1_ref:
        return None
    if isinstance(signal.l1_ref, dict):
        value = signal.l1_ref.get("rule_id") or signal.l1_ref.get("id")
        return str(value) if value is not None else None
    return None


def _rule_id(table: str, index: int) -> str:
    slug = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in str(table))
    return f"R-L2-{slug}-{index:03d}"


def _unit_normalise(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return values / norms


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _vacuity_of(signal: Signal) -> str:
    """Map a signal's trivial_reason flag to the vacuity enum."""
    trivial = str(getattr(signal, "trivial_reason", "") or "")
    if trivial in ("constant_rhs", "constant_lhs"):
        return "vacuous_in_snapshot"
    return "fires_normally"
