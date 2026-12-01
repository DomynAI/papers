# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: Tab-CoT prompt rendering, parsing, and recorded caching."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Literal

# Per-bundle file locks: concurrent N-runs for the same bundle serialize their
# cache writes so no entry is lost. The dict itself is guarded by a global lock.
_bundle_locks: dict[str, threading.Lock] = {}
_bundle_locks_mutex = threading.Lock()


def _get_bundle_lock(bundle_id: str) -> threading.Lock:
    with _bundle_locks_mutex:
        if bundle_id not in _bundle_locks:
            _bundle_locks[bundle_id] = threading.Lock()
        return _bundle_locks[bundle_id]


from verity_builder.level2.schemas import (
    ARTEFACT_TAB_COT_DIR,
    ContextBundle,
    Level2Config,
    LLMAdapter,
    TabCoTResult,
    TabCoTRow,
)

_ROLE_PRIOR = (
    'Column "{rhs}" has role={role}, non_negative={nonneg_prior}, bound_kind hint={bound_kind}. '
    "Any corrected range MUST respect the non-negativity prior and MUST mark EACH bound as "
    '"hard" (physical/domain) or "soft" (statistical monitoring threshold). '
)
_FD_STEP6 = (
    _ROLE_PRIOR + 'Does the observed data range for the RHS column "{rhs}" align with the real-world '
    "domain range? If not, give the correct range."
)
_L0_STEP6 = (
    _ROLE_PRIOR + 'Does the observed range/distribution for column "{rhs}" align with its real-world '
    "domain range? If not, give the correct range."
)
_CACHED_STEP6 = (
    _ROLE_PRIOR + "Confirm or refine the Known Level 0 assessment above - do NOT re-derive it from scratch. "
    "If you fully agree, copy it forward."
)
_PROMPT_TEMPLATE = """You are a data-quality rule auditor. You are given a candidate data-quality
signal mined deterministically from a dataset, together with the statistical
evidence that produced it. Reason about it by filling the 8-step table below,
then emit a final verdict. Output STRICTLY valid JSON and nothing else.

DOMAIN FINGERPRINT (auto-inferred; if `human_override` is true the `domain_tag`
and `human_notes` are reviewer-confirmed and authoritative — trust them):
{dataset_fingerprint}

SIGNAL:
  type: {signal_type}        source: {signal_source}
  text: {signal_text}
  LHS: {signal_lhs}    RHS: {signal_rhs}
  support / metrics: {signal_support}
  SNAPSHOT NOTE: distinct counts — LHS: {lhs_distincts}, RHS: {rhs_distinct}.
                 Columns with distinct_count <= 1 are CONSTANT in this snapshot
                 (a dependency on or to a constant column holds vacuously).

COLUMN PROFILES (LHS):
{lhs_profiles}
COLUMN PROFILE (RHS / audited column):
{rhs_profiles}

ILLUSTRATIVE ROWS (common, exception, and rare cases - already de-masked):
{row_samples}

LEVEL 0 RULES ALREADY KNOWN FOR THESE COLUMNS (do NOT reinvent these):
{l0_rules_for_columns}

{known_l0_assessment_block}

Fill EVERY row of this table. Be specific; cite the profiles and sample rows.

  Step 1 - Domain identification: what domain is this from, judging by column
           names, value distributions, and semantic types?
           -> conclusion: {{ "domain_tag": ..., "confidence": 0-1 }}
  Step 2 - Plausibility & vacuity: is this a real-world rule in this domain, AND
           does it hold only because a column named CONSTANT in the SNAPSHOT NOTE
           above is single-valued (so it can never catch a defect)? Give reasons
           for and against.
           -> {{ "plausible": "yes|no|uncertain",
                 "holds_only_vacuously": true|false, "reason": ... }}
  Step 3 - Causal direction & spuriousness: does LHS causally determine RHS, or is
           this spurious / shared-cause / an artefact of snapshot homogeneity?
           Consider reversed causality explicitly.
           -> {{ "causal_direction": "causal|spurious|shared_cause",
                 "spurious_reason": "none|constant_column|reverse_causal|sampling",
                 "explanation": ... }}
  Step 4 - Violation semantics: what would a violation mean in practice - a
           data-entry error, a system-integration error, or a genuine exception?
           -> {{ "violation_type": ..., "example_scenario": ... }}
  Step 5 - Rule formalization: express the rule as a precise, executable
           predicate (a SQL or Python boolean assertion over the columns).
           -> {{ "formal_predicate": ... }}
  Step 6 - L0 cross-check (role-aware): {step6_subquestion}
           -> {{ "range_assessment": ...,
                 "corrected_range_if_needed": {{ "low": .., "high": ..,
                                                 "low_kind": "hard|soft",
                                                 "high_kind": "hard|soft" }} }}
  Step 7 - Edge cases: list up to 3 legitimate exceptions where the rule should
           NOT apply (NULLs, special status codes, system-generated rows).
           -> {{ "exception_list": [ ... ] }}
  Step 8 - Verdict: given Steps 1-7, assign the rule type, and rate THREE numbers
           SEPARATELY (a rule can be true yet useless):
             validity_confidence      0-1: sure it is a real rule in this domain.
             formalization_confidence 0-1: sure the Step-5 predicate is correct.
             monitoring_utility       0-1: 0 = can never fire / vacuous (see Step 2),
                                           1 = would reliably flag real defects.
           Also interestingness (how non-obvious the rule is).
           -> {{ "rule_type": "Hard|Soft|Conjectured",
                 "validity_confidence": 0-1, "formalization_confidence": 0-1,
                 "monitoring_utility": 0-1, "interestingness": 0-1 }}
  Step 9 - Reviewer sign-off (real-world judgement, independent of statistics):
           validity {{valid|invalid|uncertain}}; utility {{high|medium|none}};
           vacuity {{fires_normally|vacuous_in_snapshot|tautological}} (a symbolic
           pre-check says vacuity={vacuity_hint} — confirm or override); and if
           the predicate is wrong vs real-world knowledge, provide a corrected form
           (else null). These conclusions go to the TOP-LEVEL output keys below,
           NOT in the table array.

OUTPUT FORMAT (emit exactly this JSON object, no markdown fences, no prose):
{{
  "table": [ {{ "step": 1, "sub_question": "...", "process": "...",
                "conclusion": {{ ... }} }}, ... ],
  "formal_predicate": "...",
  "rule_type": "Hard|Soft|Conjectured",
  "validity_confidence": 0.0,
  "formalization_confidence": 0.0,
  "monitoring_utility": 0.0,
  "interestingness": 0.0,
  "causal_direction": "causal|spurious|shared_cause",
  "violation_type": "...",
  "range_assessment": {{ "range_assessment": "...",
                         "corrected_range_if_needed": null
                         /* or {{ "low":.., "high":.., "low_kind":"hard|soft",
                                  "high_kind":"hard|soft" }} */ }},
  "validity": "valid|invalid|uncertain",
  "utility": "high|medium|none",
  "vacuity": "fires_normally|vacuous_in_snapshot|tautological",
  "correction": {{ "needed": false, "formal_predicate": null,
                   "natural_language": null, "corrected_range": null }}
}}"""


def _distincts(profiles: dict) -> dict:
    """Extract distinct_count per column (sorted keys for stable JSON)."""
    return {col: profiles[col].get("distinct_count") for col in sorted(profiles)}


def build_tabcot_prompt(
    bundle: ContextBundle,
    *,
    variant: Literal["fd", "l0"],
    l0_crosscheck_cache: dict,
) -> str:
    """Render the 8-step Tab-CoT prompt."""
    rhs = bundle.signal.rhs or ""
    cache_key = (bundle.signal.table, rhs)
    cached = l0_crosscheck_cache.get(cache_key) if variant == "fd" else None
    step6_subquestion = _CACHED_STEP6 if cached else (_FD_STEP6 if variant == "fd" else _L0_STEP6)
    known_block = ""
    if cached:
        known_block = f"KNOWN LEVEL 0 ASSESSMENT of {rhs}: {json.dumps(cached, sort_keys=True, ensure_ascii=False)}"

    # Distinct counts for SNAPSHOT NOTE grounding.
    lhs_distincts = _stable_json(_distincts(bundle.lhs_profiles))
    rhs_distinct = _stable_json(_distincts(bundle.rhs_profiles))

    # Role, non-negativity and bound_kind priors from the augmented RHS profile.
    rhs_profile = (bundle.rhs_profiles.get(rhs) or {}) if rhs else {}
    role = rhs_profile.get("role") or rhs_profile.get("inferred_semantic_type") or "unknown"
    nonneg = bool(rhs_profile.get("non_negative", False))
    bound_kind = rhs_profile.get("bound_kind") or "soft"

    # Symbolic vacuity pre-check seed for Step 9.
    vacuity_hint = (
        "vacuous_in_snapshot"
        if str(bundle.signal.trivial_reason or "") in ("constant_rhs", "constant_lhs")
        else "fires_normally"
    )

    return _PROMPT_TEMPLATE.format(
        dataset_fingerprint=_stable_json(bundle.dataset_fingerprint),
        signal_type=bundle.signal.signal_type,
        signal_source=bundle.signal.source,
        signal_text=bundle.signal.signal_text,
        signal_lhs=_stable_json(bundle.signal.lhs),
        signal_rhs=rhs,
        signal_support=_stable_json(bundle.signal.support),
        lhs_profiles=_stable_json(bundle.lhs_profiles),
        rhs_profiles=_stable_json(bundle.rhs_profiles),
        row_samples=_stable_json([sample.model_dump(mode="json") for sample in bundle.row_samples]),
        l0_rules_for_columns=_stable_json(bundle.l0_rules_for_columns),
        known_l0_assessment_block=known_block,
        lhs_distincts=lhs_distincts,
        rhs_distinct=rhs_distinct,
        step6_subquestion=step6_subquestion.format(
            rhs=rhs,
            role=role,
            nonneg_prior=str(nonneg).lower(),
            bound_kind=bound_kind,
        ),
        vacuity_hint=vacuity_hint,
    )


def run_tabcot_once(
    bundle: ContextBundle,
    llm: LLMAdapter,
    config: Level2Config,
    *,
    run_index: int,
    l0_crosscheck_cache: dict,
    reasoning_mode: str = "off",
) -> TabCoTResult:
    """One oracle call + parse with recorded-cache persistence."""
    variant: Literal["fd", "l0"] = "l0" if bundle.signal.source == "L0" else "fd"
    cache_key = (bundle.signal.table, bundle.signal.rhs or "")
    crosscheck_reused = variant == "fd" and cache_key in l0_crosscheck_cache
    record_path = _record_path(bundle.bundle_id)
    existing = _read_record(record_path)
    entry = existing.get(str(run_index))
    entry_reasoning = "off"
    cached_raw = ""
    if isinstance(entry, dict):
        entry_reasoning = str(entry.get("reasoning_mode") or "off")
        cached_raw = str(entry.get("raw") or "")
    # Reuse a cached run only if it actually captured a (non-blank) completion for
    # the same reasoning mode. An empty raw is a broken capture — e.g. a prior run
    # where the reasoning model truncated before emitting `content` — and must be
    # re-fetched, not replayed as a perpetual parse failure.
    if isinstance(entry, dict) and cached_raw.strip() and entry_reasoning == reasoning_mode:
        result = parse_tabcot(cached_raw)
        result = result.model_copy(
            update={
                "bundle_id": bundle.bundle_id,
                "run_index": run_index,
                "raw_text": cached_raw,
                "reasoning_mode": reasoning_mode,
                "crosscheck_reused": crosscheck_reused,
            }
        )
        return result

    prompt = build_tabcot_prompt(bundle, variant=variant, l0_crosscheck_cache=l0_crosscheck_cache)
    raw = llm.complete(
        prompt,
        model=config.oracle_model,
        temperature=config.temperature,
        reasoning=reasoning_mode,
        # The oracle reasons before emitting the 8-step JSON; a small ceiling
        # truncates the reasoning and yields empty content (parse failure). Use the
        # configured large budget — it is a ceiling only, not the actual spend.
        max_tokens=int(getattr(config, "oracle_max_tokens", 2048) or 2048),
    )
    result = parse_tabcot(raw).model_copy(
        update={
            "bundle_id": bundle.bundle_id,
            "run_index": run_index,
            "raw_text": raw,
            "reasoning_mode": reasoning_mode,
            "crosscheck_reused": crosscheck_reused,
        }
    )

    notes = list(result.notes)
    if variant == "l0" and not result.parsing_failure:
        assessment = result.range_assessment or {}
        if assessment.get("range_assessment"):
            if cache_key in l0_crosscheck_cache:
                notes.append("crosscheck_collision")
            else:
                l0_crosscheck_cache[cache_key] = assessment
    if notes:
        result = result.model_copy(update={"notes": notes})

    # Re-read inside the per-bundle lock so concurrent runs for the same bundle
    # don't clobber each other's cache entries.
    with _get_bundle_lock(bundle.bundle_id):
        on_disk = _read_record(record_path)
        on_disk[str(run_index)] = {
            "raw": raw,
            "parsed": result.model_dump(mode="json"),
            "reasoning_mode": reasoning_mode,
        }
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(on_disk, sort_keys=True, ensure_ascii=False, indent=2))
    return result


def parse_tabcot(raw: str) -> TabCoTResult:
    """JSON extraction -> section-header regex fallback -> parsing_failure=True."""
    cleaned = _strip_fences(raw or "")
    obj = _extract_json_object(cleaned)
    if isinstance(obj, dict):
        parsed = _result_from_dict(obj, raw)
        if parsed is not None:
            return parsed
    fallback = _regex_fallback(cleaned, raw)
    if fallback is not None:
        return fallback
    return TabCoTResult(
        bundle_id="",
        run_index=0,
        rows=[],
        parsing_failure=True,
        raw_text=raw,
        reasoning_mode="off",
    )


def _step8_value(obj: dict, rows: list, key: str) -> Any:
    """Read a Step-8 field from the top-level dict or the Step-8 conclusion row."""
    val = obj.get(key)
    if val is not None:
        return val
    return _conclusion_value(rows, 8, key)


def _result_from_dict(obj: dict, raw: str) -> TabCoTResult | None:
    try:
        rows = [TabCoTRow(**row) for row in obj.get("table", [])]
    except Exception:
        return None
    try:
        # Derive confidence_self = min(validity, formalization) when the split keys
        # are present; fall back to the single "confidence" field otherwise.
        validity = _to_float(_step8_value(obj, rows, "validity_confidence"))
        formal = _to_float(_step8_value(obj, rows, "formalization_confidence"))
        utility = _to_float(_step8_value(obj, rows, "monitoring_utility"))
        has_new = any(
            _step8_value(obj, rows, k) is not None for k in ("validity_confidence", "formalization_confidence")
        )
        legacy_conf = _to_float(obj.get("confidence_self") or _conclusion_value(rows, 8, "confidence"))
        confidence_self = min(validity, formal) if has_new else legacy_conf

        # Parse Step-9 top-level fields (tolerant: missing -> safe defaults)
        step9_validity = _coerce_str(obj.get("validity"), _VALID_VALIDITY, "uncertain")
        step9_utility = _coerce_str(obj.get("utility"), _VALID_UTILITY, "none")
        step9_vacuity = _coerce_str(obj.get("vacuity"), _VALID_VACUITY, "fires_normally")
        step9_correction = _safe_correction(obj.get("correction"))

        return TabCoTResult(
            bundle_id="",
            run_index=0,
            rows=rows,
            parsing_failure=False,
            raw_text=raw,
            reasoning_mode="off",
            formal_predicate=str(obj.get("formal_predicate") or _conclusion_value(rows, 5, "formal_predicate") or ""),
            rule_type=str(obj.get("rule_type") or _conclusion_value(rows, 8, "rule_type") or ""),
            confidence_self=confidence_self,
            validity_confidence=validity,
            formalization_confidence=formal,
            monitoring_utility=utility,
            interestingness=_to_float(obj.get("interestingness") or _conclusion_value(rows, 8, "interestingness")),
            causal_direction=str(obj.get("causal_direction") or _conclusion_value(rows, 3, "causal_direction") or ""),
            violation_type=str(obj.get("violation_type") or _conclusion_value(rows, 4, "violation_type") or ""),
            range_assessment=_range_dict(obj.get("range_assessment") or (rows and rows[5].conclusion) or {}),
            validity=step9_validity,
            utility=step9_utility,
            vacuity=step9_vacuity,
            correction=step9_correction,
        )
    except Exception:
        return None


def _regex_fallback(cleaned: str, raw: str) -> TabCoTResult | None:
    parsed_rows: list[TabCoTRow] = []
    for step in range(1, 9):
        row = _parse_step_block(cleaned, step)
        if row is not None:
            parsed_rows.append(row)
    formal_predicate = (
        _extract_label(cleaned, "formal_predicate") or _conclusion_value(parsed_rows, 5, "formal_predicate") or ""
    )
    rule_type = _extract_label(cleaned, "rule_type") or _conclusion_value(parsed_rows, 8, "rule_type") or ""
    interestingness = _to_float(
        _extract_label(cleaned, "interestingness") or _conclusion_value(parsed_rows, 8, "interestingness")
    )
    causal_direction = (
        _extract_label(cleaned, "causal_direction") or _conclusion_value(parsed_rows, 3, "causal_direction") or ""
    )
    violation_type = (
        _extract_label(cleaned, "violation_type") or _conclusion_value(parsed_rows, 4, "violation_type") or ""
    )
    range_assessment = _range_dict(
        {
            "range_assessment": _extract_label(cleaned, "range_assessment")
            or _conclusion_value(parsed_rows, 6, "range_assessment")
            or "",
            "corrected_range_if_needed": _extract_label(cleaned, "corrected_range_if_needed")
            or _conclusion_value(parsed_rows, 6, "corrected_range_if_needed"),
        }
    )
    # Derive confidence_self from split fields; fall back to the single "confidence" field.
    validity = _to_float(
        _extract_label(cleaned, "validity_confidence") or _conclusion_value(parsed_rows, 8, "validity_confidence")
    )
    formal = _to_float(
        _extract_label(cleaned, "formalization_confidence")
        or _conclusion_value(parsed_rows, 8, "formalization_confidence")
    )
    utility = _to_float(
        _extract_label(cleaned, "monitoring_utility") or _conclusion_value(parsed_rows, 8, "monitoring_utility")
    )
    has_new = bool(
        _extract_label(cleaned, "validity_confidence")
        or _conclusion_value(parsed_rows, 8, "validity_confidence")
        or _extract_label(cleaned, "formalization_confidence")
        or _conclusion_value(parsed_rows, 8, "formalization_confidence")
    )
    legacy_conf = _to_float(_extract_label(cleaned, "confidence") or _conclusion_value(parsed_rows, 8, "confidence"))
    confidence_self = min(validity, formal) if has_new else legacy_conf
    # Parse Step-9 top-level fields via _extract_label (tolerant)
    step9_validity = _coerce_str(_extract_label(cleaned, "validity"), _VALID_VALIDITY, "uncertain")
    step9_utility = _coerce_str(_extract_label(cleaned, "utility"), _VALID_UTILITY, "none")
    step9_vacuity = _coerce_str(_extract_label(cleaned, "vacuity"), _VALID_VACUITY, "fires_normally")
    step9_correction = _safe_correction(_extract_label(cleaned, "correction"))

    if not formal_predicate:
        return None
    parsing_failure = not bool(rule_type)
    rows = _complete_rows(parsed_rows) if not parsing_failure else parsed_rows
    return TabCoTResult(
        bundle_id="",
        run_index=0,
        rows=rows,
        parsing_failure=parsing_failure,
        raw_text=raw,
        reasoning_mode="off",
        formal_predicate=formal_predicate,
        rule_type=rule_type,
        confidence_self=confidence_self,
        validity_confidence=validity,
        formalization_confidence=formal,
        monitoring_utility=utility,
        interestingness=interestingness,
        causal_direction=causal_direction,
        violation_type=violation_type,
        range_assessment=range_assessment,
        validity=step9_validity,
        utility=step9_utility,
        vacuity=step9_vacuity,
        correction=step9_correction,
    )


def _complete_rows(parsed_rows: list[TabCoTRow]) -> list[TabCoTRow]:
    by_step = {row.step: row for row in parsed_rows}
    completed: list[TabCoTRow] = []
    for step in range(1, 9):
        completed.append(
            by_step.get(
                step,
                TabCoTRow(step=step, sub_question=f"Step {step}", process="", conclusion={}),
            )
        )
    return completed


def _parse_step_block(text: str, step: int) -> TabCoTRow | None:
    pattern = re.compile(rf"(?ims)^\s*step\s*{step}\b(?P<body>.*?)(?=^\s*step\s*[1-8]\b|\Z)")
    match = pattern.search(text)
    if not match:
        return None
    body = match.group("body").strip()
    conclusion: dict = {}
    _FLOAT_KEYS = frozenset(
        {
            "confidence",
            "interestingness",
            "validity_confidence",
            "formalization_confidence",
            "monitoring_utility",
        }
    )
    for key in (
        "domain_tag",
        "confidence",
        "plausible",
        "holds_only_vacuously",
        "reason",
        "causal_direction",
        "spurious_reason",
        "explanation",
        "violation_type",
        "example_scenario",
        "formal_predicate",
        "range_assessment",
        "corrected_range_if_needed",
        "exception_list",
        "rule_type",
        "validity_confidence",
        "formalization_confidence",
        "monitoring_utility",
        "interestingness",
    ):
        value = _extract_label(body, key)
        if value is None:
            continue
        conclusion[key] = _to_float(value) if key in _FLOAT_KEYS else value
    sub_question = body.splitlines()[0].strip() if body.splitlines() else f"Step {step}"
    return TabCoTRow(step=step, sub_question=sub_question, process=body, conclusion=conclusion)


def _extract_json_object(text: str) -> Any:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, end = decoder.raw_decode(text[match.start() :])
        except ValueError:
            continue
        trailing = text[match.start() + end :].strip()
        if trailing:
            continue
        return obj
    return None


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_label(text: str, label: str) -> str | None:
    match = re.search(rf"(?im)\b{re.escape(label)}\b\s*[:=]\s*(.+)$", text)
    if not match:
        return None
    value = match.group(1).strip().rstrip(",")
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return value


def _corrected_range(value: Any) -> Any:
    """Normalise corrected_range_if_needed: pass None/scalars through; type dict bounds."""
    if not isinstance(value, dict):
        return value  # None or a plain scalar string, passed through unchanged
    out = {"low": value.get("low"), "high": value.get("high")}
    for edge in ("low_kind", "high_kind"):
        kind = str(value.get(edge) or "soft").lower()
        out[edge] = kind if kind in ("hard", "soft") else "soft"
    return out


def _range_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return {
            "range_assessment": value.get("range_assessment") or "",
            "corrected_range_if_needed": _corrected_range(value.get("corrected_range_if_needed")),
        }
    if value in (None, ""):
        return {}
    return {"range_assessment": str(value), "corrected_range_if_needed": None}


def _conclusion_value(rows: list[TabCoTRow], step: int, field: str) -> Any:
    for row in rows:
        if row.step == step:
            return row.conclusion.get(field)
    return None


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# Step-9 parsing helpers
_VALID_VALIDITY = frozenset({"valid", "invalid", "uncertain"})
_VALID_UTILITY = frozenset({"high", "medium", "none"})
_VALID_VACUITY = frozenset({"fires_normally", "vacuous_in_snapshot", "tautological"})


def _coerce_str(value: Any, allowed: frozenset, default: str) -> str:
    """Coerce `value` to one of the allowed strings; return `default` if unrecognised."""
    text = str(value or "").strip().lower()
    return text if text in allowed else default


def _safe_correction(value: Any) -> dict:
    """Normalise the Step-9 correction dict; return {} on anything unparseable."""
    if isinstance(value, dict):
        return {
            "needed": bool(value.get("needed")),
            "formal_predicate": value.get("formal_predicate"),
            "natural_language": value.get("natural_language"),
            "corrected_range": value.get("corrected_range"),
        }
    if isinstance(value, str):
        try:
            obj = json.loads(value)
            if isinstance(obj, dict):
                return _safe_correction(obj)
        except (ValueError, TypeError):
            pass
    return {}


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, indent=2)


def _record_path(bundle_id: str) -> Path:
    return Path.cwd() / ARTEFACT_TAB_COT_DIR / f"{bundle_id}.json"


def _read_record(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def run_tabcot_batch(
    bundle: ContextBundle,
    llm: LLMAdapter,
    config: Level2Config,
    *,
    run_indices: list[int],
    l0_crosscheck_cache: dict,
    reasoning_mode: str = "on",
) -> list[TabCoTResult]:
    """Fetch multiple Tab-CoT completions for the same bundle in a single n-sample request.

    Cached runs are served from disk; uncached ones are fetched via ``llm.complete_n``
    and written back to the per-bundle record file. Unlike ``run_tabcot_once``, an L0
    run here neither fills ``l0_crosscheck_cache`` nor notes a cross-check collision.
    """
    if not run_indices:
        return []

    variant: Literal["fd", "l0"] = "l0" if bundle.signal.source == "L0" else "fd"
    cache_key = (bundle.signal.table, bundle.signal.rhs or "")
    crosscheck_reused = variant == "fd" and cache_key in l0_crosscheck_cache
    record_path = _record_path(bundle.bundle_id)
    existing = _read_record(record_path)

    cached: dict[int, TabCoTResult] = {}
    needed: list[int] = []
    for run_index in run_indices:
        entry = existing.get(str(run_index))
        if (
            isinstance(entry, dict)
            and str(entry.get("raw") or "").strip()
            and str(entry.get("reasoning_mode") or "off") == reasoning_mode
        ):
            raw = str(entry["raw"])
            result = parse_tabcot(raw).model_copy(
                update={
                    "bundle_id": bundle.bundle_id,
                    "run_index": run_index,
                    "raw_text": raw,
                    "reasoning_mode": reasoning_mode,
                    "crosscheck_reused": crosscheck_reused,
                }
            )
            cached[run_index] = result
        else:
            needed.append(run_index)

    new_results: dict[int, TabCoTResult] = {}
    if needed:
        prompt = build_tabcot_prompt(bundle, variant=variant, l0_crosscheck_cache=l0_crosscheck_cache)
        complete_n_fn = getattr(llm, "complete_n", None)
        if complete_n_fn is not None:
            raws = complete_n_fn(
                prompt,
                n=len(needed),
                model=config.oracle_model,
                temperature=config.temperature,
                reasoning=reasoning_mode,
                max_tokens=int(getattr(config, "oracle_max_tokens", 2048) or 2048),
            )
        else:
            raws = [
                llm.complete(
                    prompt,
                    model=config.oracle_model,
                    temperature=config.temperature,
                    reasoning=reasoning_mode,
                    max_tokens=int(getattr(config, "oracle_max_tokens", 2048) or 2048),
                )
                for _ in needed
            ]

        with _get_bundle_lock(bundle.bundle_id):
            on_disk = _read_record(record_path)
            for run_index, raw in zip(needed, raws):
                result = parse_tabcot(raw).model_copy(
                    update={
                        "bundle_id": bundle.bundle_id,
                        "run_index": run_index,
                        "raw_text": raw,
                        "reasoning_mode": reasoning_mode,
                        "crosscheck_reused": crosscheck_reused,
                    }
                )
                new_results[run_index] = result
                on_disk[str(run_index)] = {
                    "raw": raw,
                    "parsed": result.model_dump(mode="json"),
                    "reasoning_mode": reasoning_mode,
                }
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(on_disk, sort_keys=True, ensure_ascii=False, indent=2))

    all_results = {**cached, **new_results}
    return [all_results[idx] for idx in run_indices if idx in all_results]
