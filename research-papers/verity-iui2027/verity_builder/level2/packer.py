# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: structured context packing and batching."""

from __future__ import annotations

import copy
import json
from typing import Any

from verity_builder.level2.schemas import (
    ContextBundle,
    DomainFingerprint,
    Level2Config,
    RowSample,
    Signal,
)

_CORE_PROFILE_FIELDS = (
    "physical_dtype",
    "null_rate",
    "distinct_count",
    "cardinality_class",
    "p1",
    "p5",
    "p25",
    "p50",
    "p75",
    "p95",
    "p99",
    "top_k",
    "entropy",
    "inferred_semantic_type",
    "semantic_type_confidence",
)
_PROFILE_TRIM_STEPS = (
    ("entropy",),
    ("p1", "p99"),
    ("p5", "p95"),
    ("cardinality_class",),
)
_MINIMAL_PROFILE_FIELDS = frozenset(
    {
        "physical_dtype",
        "null_rate",
        "distinct_count",
        "p25",
        "p50",
        "p75",
        "inferred_semantic_type",
        "semantic_type_confidence",
        "missing_profile",
    }
)
_TOP_K_STEPS = (5, 3, 0)


def pack_context(
    signal: Signal,
    samples: list[RowSample],
    fingerprint: DomainFingerprint,
    profiling_pack: dict,
    l0_catalog: dict,
    config: Level2Config,
    *,
    enriched: bool = False,
) -> ContextBundle:
    """Assemble one token-budgeted ContextBundle for a single signal.

    When ``enriched=True`` (the second pass), a larger budget is used and
    ``boundary``/``residual`` counterexample rows are preserved instead of trimmed.
    """
    warnings: list[str] = []
    lhs_profiles = _resolve_profiles(profiling_pack, signal.table, signal.lhs, warnings)
    rhs_cols = [signal.rhs] if signal.rhs else []
    rhs_profiles = _resolve_profiles(profiling_pack, signal.table, rhs_cols, warnings)
    row_samples = [sample.model_copy(deep=True) for sample in samples]
    l0_rules = _collect_l0_rules(signal, l0_catalog)
    draft = {
        "bundle_id": signal.signal_id,
        "signal": signal.model_dump(mode="json"),
        "lhs_profiles": lhs_profiles,
        "rhs_profiles": rhs_profiles,
        "dataset_fingerprint": fingerprint.model_dump(mode="json"),
        "row_samples": [sample.model_dump(mode="json") for sample in row_samples],
        "l0_rules_for_columns": l0_rules,
        "token_estimate": 0,
        "trimmed": [],
        "warnings": list(warnings),
    }
    draft["token_estimate"] = _estimate_bundle_tokens(draft)

    if enriched:
        # Counterexample summary for the enriched pass-2 bundle: how many violating/boundary rows the oracle can
        # study, plus the signal's support stats.
        n_counterexamples = sum(
            1 for s in row_samples if str(getattr(s, "tier", "")).lower() in ("residual", "boundary")
        )
        draft["violation_summary"] = {
            "n_counterexample_rows": n_counterexamples,
            "n_sample_rows": len(row_samples),
            "support": dict(signal.support or {}),
        }

    trimmed: list[str] = []
    _apply_budget(draft, config, trimmed, enriched=enriched)
    draft["trimmed"] = trimmed
    draft["token_estimate"] = _estimate_bundle_tokens(draft)
    return ContextBundle(**draft)


def pack_all(
    signals: list[Signal],
    samples: dict[str, list[RowSample]],
    fingerprint: DomainFingerprint,
    profiling_pack: dict,
    l0_catalog: dict,
    config: Level2Config,
) -> list[ContextBundle]:
    """Pack every signal; deterministic order; writes nothing."""
    return [
        pack_context(
            signal=signal,
            samples=samples.get(signal.signal_id, []),
            fingerprint=fingerprint,
            profiling_pack=profiling_pack,
            l0_catalog=l0_catalog,
            config=config,
        )
        for signal in signals
    ]


def batch_bundles(
    bundles: list[ContextBundle],
    config: Level2Config,
) -> list[list[ContextBundle]]:
    """Group bundles into batches of config.batch_size (clamped to 8..16)."""
    if not bundles:
        return []
    size = min(16, max(8, int(config.batch_size)))
    return [bundles[idx : idx + size] for idx in range(0, len(bundles), size)]


def estimate_tokens(payload: object) -> int:
    """Tiktoken cl100k_base if importable, else len(json)/4 chars-per-token."""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, (len(text) + 3) // 4)


def _apply_budget(
    draft: dict[str, Any],
    config: Level2Config,
    trimmed: list[str],
    *,
    enriched: bool = False,
) -> None:
    budget = int(
        getattr(config, "token_budget_ambiguous", config.token_budget_per_bundle)
        if enriched
        else config.token_budget_per_bundle
    )
    if draft["token_estimate"] <= budget:
        return

    if _trim_profile_fields(draft, budget, trimmed):
        return
    if _trim_top_k(draft, budget, trimmed):
        return
    if enriched:
        # In enriched mode, preserve boundary/residual rows — skip _trim_row_samples
        if draft["token_estimate"] > budget and "budget_exceeded_minimal" not in trimmed:
            trimmed.append("budget_exceeded_minimal")
        return
    if _trim_row_samples(draft, budget, trimmed):
        return

    if draft["token_estimate"] > budget and "budget_exceeded_minimal" not in trimmed:
        trimmed.append("budget_exceeded_minimal")


def _trim_profile_fields(draft: dict[str, Any], budget: int, trimmed: list[str]) -> bool:
    for fields in _PROFILE_TRIM_STEPS:
        removed = _drop_profile_fields(draft, fields)
        if not removed:
            continue
        trimmed.append(f"profile_fields:{','.join(removed)}")
        draft["token_estimate"] = _estimate_bundle_tokens(draft)
        if draft["token_estimate"] <= budget:
            return True
    return False


def _trim_top_k(draft: dict[str, Any], budget: int, trimmed: list[str]) -> bool:
    for limit in _TOP_K_STEPS:
        changed = False
        for profile in _all_profiles(draft):
            top_k = profile.get("top_k")
            if not isinstance(top_k, list):
                continue
            if limit == 0:
                changed = profile.pop("top_k", None) is not None or changed
            elif len(top_k) > limit:
                profile["top_k"] = top_k[:limit]
                changed = True
        if not changed:
            continue
        trimmed.append("top_k->drop" if limit == 0 else f"top_k->{limit}")
        draft["token_estimate"] = _estimate_bundle_tokens(draft)
        if draft["token_estimate"] <= budget:
            return True
    return False


def _trim_row_samples(draft: dict[str, Any], budget: int, trimmed: list[str]) -> bool:
    if _drop_sample_tier(draft, "boundary"):
        trimmed.append("row_samples:drop_boundary")
        draft["token_estimate"] = _estimate_bundle_tokens(draft)
        if draft["token_estimate"] <= budget:
            return True
    if _drop_sample_tier(draft, "residual"):
        trimmed.append("row_samples:drop_residual")
        draft["token_estimate"] = _estimate_bundle_tokens(draft)
        if draft["token_estimate"] <= budget:
            return True
    return False


def _estimate_bundle_tokens(draft: dict[str, Any]) -> int:
    estimate = int(draft.get("token_estimate", 0) or 0)
    for _ in range(8):
        payload = dict(draft)
        payload["token_estimate"] = estimate
        new_estimate = estimate_tokens(payload)
        if new_estimate == estimate:
            return new_estimate
        estimate = new_estimate
    return estimate


def _drop_profile_fields(draft: dict[str, Any], fields: tuple[str, ...]) -> list[str]:
    removed: list[str] = []
    for field in fields:
        changed = False
        for profile in _all_profiles(draft):
            if field in _MINIMAL_PROFILE_FIELDS:
                continue
            if field in profile:
                profile.pop(field, None)
                changed = True
        if changed:
            removed.append(field)
    return removed


def _drop_sample_tier(draft: dict[str, Any], tier: str) -> bool:
    kept = [sample for sample in draft["row_samples"] if sample.get("tier") != tier]
    changed = len(kept) != len(draft["row_samples"])
    if changed:
        draft["row_samples"] = kept
    return changed


def _all_profiles(draft: dict[str, Any]) -> list[dict[str, Any]]:
    return [draft["lhs_profiles"][col] for col in sorted(draft["lhs_profiles"])] + [
        draft["rhs_profiles"][col] for col in sorted(draft["rhs_profiles"])
    ]


def _resolve_profiles(
    profiling_pack: dict,
    table_id: str,
    columns: list[str],
    warnings: list[str],
) -> dict[str, dict[str, Any]]:
    table = (profiling_pack.get("tables") or {}).get(table_id) or {}
    structural = table.get("structural") or {}
    source_columns = structural.get("columns") or {}
    resolved: dict[str, dict[str, Any]] = {}
    for col in sorted(columns):
        raw = source_columns.get(col)
        if not raw:
            warning = f"missing_profile:{col}"
            if warning not in warnings:
                warnings.append(warning)
            resolved[col] = {"physical_dtype": "unknown", "missing_profile": True}
            continue
        resolved[col] = _flatten_profile(raw)
    return resolved


def _flatten_profile(raw: dict[str, Any]) -> dict[str, Any]:
    distributional = raw.get("distributional") or {}
    numeric = distributional.get("numeric") or {}
    categorical = distributional.get("categorical") or {}
    profile = {
        "physical_dtype": raw.get("physical_dtype"),
        "null_rate": raw.get("null_rate"),
        "distinct_count": raw.get("distinct_count"),
        "cardinality_class": raw.get("cardinality_class"),
        "p1": numeric.get("p1"),
        "p5": numeric.get("p5"),
        "p25": numeric.get("p25"),
        "p50": numeric.get("p50"),
        "p75": numeric.get("p75"),
        "p95": numeric.get("p95"),
        "p99": numeric.get("p99"),
        "top_k": _json_safe(copy.deepcopy(categorical.get("top_k"))),
        "entropy": categorical.get("entropy_bits"),
        "inferred_semantic_type": raw.get("inferred_semantic_type"),
        "semantic_type_confidence": raw.get("semantic_type_confidence"),
    }
    cleaned = {key: _json_safe(value) for key, value in profile.items() if value is not None}
    return {key: cleaned[key] for key in _CORE_PROFILE_FIELDS if key in cleaned}


def _collect_l0_rules(signal: Signal, l0_catalog: dict) -> list[dict[str, Any]]:
    columns = set(signal.columns)
    rules: list[dict[str, Any]] = []
    for rule in l0_catalog.get("rules", []):
        if rule.get("table") != signal.table:
            continue
        column = rule.get("column")
        if column not in columns:
            continue
        rules.append(
            {
                "column": column,
                "rule_id": rule.get("rule_id"),
                "rule_family": rule.get("rule_family"),
                "rule_type": rule.get("rule_type"),
                "formal_predicate": rule.get("formal_predicate"),
                "natural_language": rule.get("natural_language"),
                "evidence": _json_safe(copy.deepcopy(rule.get("evidence") or {})),
            }
        )
    rules.sort(key=lambda item: (str(item.get("column") or ""), str(item.get("rule_id") or "")))
    return rules


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return [_json_safe(item) for item in sorted(value, key=str)]
    return value
