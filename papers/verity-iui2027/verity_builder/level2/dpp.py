# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: DPP-based interestingness scoring."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from verity_builder.level2.consistency import ConsistencyResult
from verity_builder.level2.schemas import Level2Config

SCORE_DIMS: tuple[str, ...] = (
    "statistical_support",
    "semantic_novelty_vs_L0",
    "causal_strength",
    "domain_specificity",
    "column_coverage_diversity",
)

_JITTER = 1e-9
_STOP_GAIN = 1e-12

_CAUSAL_WEIGHT = {
    "causal": 1.0,
    "shared_cause": 0.5,
    "spurious": 0.0,
}

_FAMILY_WEIGHT = {
    "CFD": 1.0,
    "DC": 1.0,
    "AFD": 0.6,
    "FD": 0.6,
    "PFD": 0.6,
    "IND": 0.6,  # cross-table analogue of an FD (exact, structural)
    "ORDERING": 0.4,
    "RANGE": 0.2,
}


def score_vector(
    rule: ConsistencyResult,
    l0_catalog: dict,
    profiling_pack: dict,
    *,
    embedder: Any,
    l0_embeddings: np.ndarray | None = None,
) -> np.ndarray:
    """Return the fixed 5D DPP score vector for one candidate rule."""
    del profiling_pack

    signal = rule["signal"]
    support = _clip01(_support_value(signal.support))

    if l0_embeddings is None:
        l0_embeddings, _ = _embed_l0_rules(l0_catalog, embedder=embedder)
    novelty = _semantic_novelty(rule, l0_catalog, embedder=embedder, l0_embeddings=l0_embeddings)

    causal_base = _CAUSAL_WEIGHT.get(str(rule.get("causal_direction") or "").lower(), 0.25)
    causal_agreement = _clip01(
        float(
            (rule.get("field_agreement") or {}).get("causal_direction", rule.get("structural_agreement_rate", 0.0))
            or 0.0
        )
    )
    causal_strength = _clip01(causal_base * causal_agreement)

    domain_confidence = _clip01(float(rule.get("domain_confidence", 0.0) or 0.0))
    family_weight = _clip01(_FAMILY_WEIGHT.get(str(signal.signal_type).upper(), 0.5))
    domain_specificity = _clip01(0.5 * domain_confidence + 0.5 * family_weight)

    columns = list(dict.fromkeys(rule.get("columns") or signal.columns or []))
    coverage = _clip01(min(1.0, len(columns) / 4.0))

    vector = np.asarray(
        [support, novelty, causal_strength, domain_specificity, coverage],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(vector)):
        warnings.warn("Non-finite DPP score component encountered; replacing with 0.0", RuntimeWarning)
        vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    vector = np.clip(vector, 0.0, 1.0).astype(np.float64, copy=False)
    assert vector.shape == (len(SCORE_DIMS),)
    assert np.all(np.isfinite(vector))
    assert np.all((vector >= 0.0) & (vector <= 1.0))
    return vector


def build_kernel(vectors: np.ndarray) -> np.ndarray:
    """Build the symmetric PSD DPP kernel from score vectors."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"vectors must be 2D, got shape {matrix.shape}")
    kernel = matrix @ matrix.T
    kernel = 0.5 * (kernel + kernel.T)
    if kernel.size:
        kernel = kernel + (_JITTER * np.eye(kernel.shape[0], dtype=np.float64))
    return kernel


def dpp_select(
    rules: list[ConsistencyResult],
    vectors: np.ndarray,
    config: Level2Config,
) -> tuple[list[ConsistencyResult], dict[str, float]]:
    """Greedy MAP-DPP selection with per-rule marginal log-det interestingness."""
    del config

    n_rules = len(rules)
    if n_rules == 0:
        return [], {}
    if n_rules == 1:
        return [rules[0]], {_rule_id(rules[0]): 1.0}

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.shape != (n_rules, len(SCORE_DIMS)):
        raise ValueError(f"vectors must have shape ({n_rules}, {len(SCORE_DIMS)}), got {matrix.shape}")

    kernel = build_kernel(matrix)
    selected_indices: list[int] = []
    remaining = set(range(n_rules))
    selected_gains: dict[int, float] = {}
    final_remaining_gains = {
        idx: float(np.log(max(kernel[idx, idx], np.finfo(np.float64).tiny))) for idx in range(n_rules)
    }

    while remaining:
        inverse = _selected_inverse(kernel, selected_indices)
        gains: dict[int, float] = {}
        for idx in remaining:
            conditional = _conditional_variance(kernel, idx, selected_indices, inverse)
            gains[idx] = float(np.log(max(conditional, np.finfo(np.float64).tiny)))

        best_idx = min(remaining, key=lambda idx: (-gains[idx], _rule_id(rules[idx])))
        best_gain = gains[best_idx]
        final_remaining_gains = gains
        if best_gain <= _STOP_GAIN:
            break

        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        selected_gains[best_idx] = best_gain

    raw_scores = {
        idx: selected_gains.get(
            idx, final_remaining_gains.get(idx, float(np.log(max(kernel[idx, idx], np.finfo(np.float64).tiny))))
        )
        for idx in range(n_rules)
    }
    normalised = _normalise_scores(raw_scores, rules)
    return [rules[idx] for idx in selected_indices], normalised


def _embed_l0_rules(l0_catalog: dict, *, embedder: Any) -> tuple[np.ndarray, list[str]]:
    """Embed L0 rule natural-language strings once in stable rule-id order."""
    rules = list(l0_catalog.get("rules") or [])
    if not rules:
        return np.zeros((0, 0), dtype=np.float64), []
    ordered = sorted(rules, key=lambda rule: str(rule.get("rule_id") or ""))
    texts = [str(rule.get("natural_language") or rule.get("description") or "") for rule in ordered]
    embeddings = np.asarray(embedder.encode(texts, convert_to_numpy=True), dtype=np.float64)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    return _unit_normalise(embeddings), texts


def _semantic_novelty(
    rule: ConsistencyResult,
    l0_catalog: dict,
    *,
    embedder: Any,
    l0_embeddings: np.ndarray | None,
) -> float:
    if not (l0_catalog.get("rules") or []):
        return 1.0
    if l0_embeddings is None or l0_embeddings.size == 0:
        return 1.0
    text = str(rule.get("natural_language") or rule.get("formal_predicate") or rule["signal"].signal_text or "")
    rule_embedding = np.asarray(embedder.encode([text], convert_to_numpy=True), dtype=np.float64)
    if rule_embedding.ndim == 1:
        rule_embedding = rule_embedding.reshape(1, -1)
    unit = _unit_normalise(rule_embedding)
    max_cos = float(np.max(unit @ l0_embeddings.T))
    return _clip01(1.0 - max_cos)


def _support_value(support: dict) -> float:
    if support.get("support_rate") is not None:
        try:
            return float(support["support_rate"])
        except (TypeError, ValueError):
            return 0.0
    if support.get("g1") is not None:
        try:
            return 1.0 - float(support["g1"])
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _conditional_variance(
    kernel: np.ndarray,
    index: int,
    selected_indices: list[int],
    inverse: np.ndarray | None,
) -> float:
    value = float(kernel[index, index])
    if not selected_indices or inverse is None:
        return max(value, 0.0)
    cross = kernel[index, selected_indices]
    conditional = value - float(cross @ inverse @ cross.T)
    return max(conditional, 0.0)


def _selected_inverse(kernel: np.ndarray, selected_indices: list[int]) -> np.ndarray | None:
    if not selected_indices:
        return None
    selected_kernel = kernel[np.ix_(selected_indices, selected_indices)]
    try:
        return np.linalg.inv(selected_kernel)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(selected_kernel)


def _normalise_scores(raw_scores: dict[int, float], rules: list[ConsistencyResult]) -> dict[str, float]:
    values = list(raw_scores.values())
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return {_rule_id(rule): 1.0 for rule in rules}
    return {_rule_id(rules[idx]): _clip01((score - lo) / (hi - lo)) for idx, score in raw_scores.items()}


def _rule_id(rule: ConsistencyResult) -> str:
    signal = rule.get("signal")
    if signal is not None:
        return str(signal.signal_id)
    return str(rule.get("bundle_id") or "")


def _unit_normalise(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return values / norms


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
