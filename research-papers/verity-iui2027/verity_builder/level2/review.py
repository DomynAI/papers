# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2 — review-time LLM augmentation for the human-review list.

This module is **not** part of the deterministic ``synthesize_level2`` pipeline. It is
a *post-hoc* layer the review workspace runs once a catalog exists (stage 6 in
``verity_web/pipeline.py``), using the same injected ``LLMAdapter`` contract. Each
rule's review covers three things:

1. **Agreement**: how much the N Tab-CoT runs agree per reasoning step, measured
   from their stored conclusions rather than by exact JSON match. Low agreement
   puts the rule in the NEEDS_JUDGMENT lane; the scores are surfaced for the human
   and persisted for later evaluation.
2. **Logic**: whether the rule is valid in the real world, independently of its
   statistical support (a strong FD/DC can still be a coincidence or have reversed
   causality), whether a violation would flag a real defect, and whether it holds
   only vacuously.
3. **Correction**: a rewrite of the predicate / natural language / range when
   real-world knowledge says the mined rule is wrong, *preserving the original*.

In ``"merged"`` mode (the default) logic and correction come from the Tab-CoT
Step-9 consensus, with no oracle call. In ``"standalone"`` mode one oracle call per
rule judges them and explains the largest agreement split.

The assembled list is sorted by lane, then by utility score. Rules judged invalid or
vacuous are kept, in the SUPPRESSED lane, so nothing is silently dropped. Results are
cached to ``07_l2_human_review.json``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from verity_builder.level2 import taxonomy
from verity_builder.level2.consistency import _modal_value
from verity_builder.level2.schemas import Level2Config, LLMAdapter
from verity_builder.level2.tabcot import _extract_json_object, _strip_fences

# How a logic verdict damps a rule's rank in the human-review ordering. A rule is
# never *deleted* by this — an illogical rule still appears, just far down.
_LOGIC_FACTOR: dict[str, float] = {"yes": 1.0, "uncertain": 0.6, "no": 0.25}
_VALID_VERDICTS = ("yes", "no", "uncertain")
_LOGIC_ORDER: dict[str, int] = {"yes": 0, "uncertain": 1, "no": 2}

# Utility-aware ordering factors.
_VALIDITY_FACTOR: dict[str, float] = {"valid": 1.0, "uncertain": 0.5, "invalid": 0.1}
_UTILITY_FACTOR: dict[str, float] = {"high": 1.0, "medium": 0.7, "none": 0.1}
_VACUITY_PENALTY: dict[str, float] = {"fires_normally": 0.0, "vacuous_in_snapshot": 0.9, "tautological": 0.95}
# Lane order for the primary sort key (CONFIRMED reads first).
_LANE_ORDER: dict[str, int] = {"CONFIRMED": 0, "NEEDS_JUDGMENT": 1, "SUPPRESSED": 2}

_REVIEW_SCHEMA_VERSION = "l2_human_review/1.4"

_VALIDITY = frozenset({"valid", "invalid", "uncertain"})
_UTILITY = frozenset({"high", "medium", "none"})
_VACUITY = frozenset({"fires_normally", "vacuous_in_snapshot", "tautological"})

_LOGICAL_TO_VALIDITY: dict[str, str] = {"yes": "valid", "no": "invalid", "uncertain": "uncertain"}
_VALIDITY_TO_LOGICAL: dict[str, str] = {"valid": "yes", "invalid": "no", "uncertain": "uncertain"}


def _coerce(value: Any, allowed: frozenset, default: str) -> str:
    """Coerce value to one of the allowed strings; return default if unrecognised."""
    text = str(value or "").strip().lower()
    return text if text in allowed else default


def _compact_profiles(bundle: dict | None, *, limit: int) -> str:
    if not bundle:
        return "(profiles unavailable)"
    profiles = {
        "lhs": bundle.get("lhs_profiles") or {},
        "rhs": bundle.get("rhs_profiles") or {},
    }
    text = json.dumps(profiles, ensure_ascii=False, default=str, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + " …(truncated)"


def _compact_samples(bundle: dict | None, *, limit: int, tiers: tuple = ()) -> str:
    if not bundle:
        return "(samples unavailable)"
    rows = [s.get("row") for s in (bundle.get("row_samples") or []) if not tiers or s.get("tier") in tiers]
    text = json.dumps(rows, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " …(truncated)"


def _is_ambiguous(rule: dict, agreement_overall: float, verdict_hint: str | None, config: Level2Config) -> bool:
    """Return True when the rule needs an enriched evidence bundle.

    Triggers on MEASURED disagreement or an uncertain prior verdict.  No LLM
    call — reads only fields already present on the catalog row.
    """
    low_agreement = float(agreement_overall or 0.0) < float(getattr(config, "agreement_ambiguous_max", 0.75))
    structural = str(rule.get("family") or rule.get("signal_source") or "").upper() in {
        "COMPLETENESS",
        "FORMAT",
        "UNIQUENESS",
        "RANGE",
    }
    conf_low = float(rule.get("confidence_score") or 0.0) < float(config.conf_hard)
    return (low_agreement or verdict_hint == "uncertain") and not (structural and not low_agreement) and conf_low


def _counterexamples(bundle: dict | None, limit: int = 1400) -> str:
    """Residual + boundary rows from the stored bundle — no re-sampling."""
    if not bundle:
        return ""
    rows = [s for s in (bundle.get("row_samples") or []) if s.get("tier") in ("residual", "boundary")]
    if not rows:
        return ""
    items = [{"tier": s.get("tier"), "why": s.get("note"), "row": s.get("row")} for s in rows]
    text = json.dumps(items, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " …(truncated)"


def _violation_summary(bundle: dict | None, rule: dict) -> str:
    """Violation counts derivable from stored tiers + rule support stats; no data re-read."""
    rs = rule.get("support") or {}
    n_resid = sum(1 for s in (bundle or {}).get("row_samples", []) if s.get("tier") == "residual")
    return json.dumps(
        {"residual_rows_shown": n_resid, "g1": rs.get("g1"), "support_rate": rs.get("support_rate")},
        ensure_ascii=False,
        default=str,
    )


def _per_step_conclusions(parsed_runs: list[dict]) -> str:
    """List, for each Tab-CoT step 1-8, the conclusion every run reached.

    The judge rates agreement over this list.
    """
    by_step: dict[int, list] = {step: [] for step in range(1, 9)}
    for run in parsed_runs:
        for row in run.get("rows") or []:
            try:
                step = int(row.get("step", 0) or 0)
            except (TypeError, ValueError):
                continue
            if step in by_step:
                by_step[step].append(row.get("conclusion") or {})
    lines = []
    for step in range(1, 9):
        conclusions = by_step[step]
        if conclusions:
            lines.append(f"Step {step}: {json.dumps(conclusions, ensure_ascii=False, default=str)}")
    return "\n".join(lines) if lines else "(no parsed runs available)"


def _vacuity_hint(rule: dict) -> str:
    """Derive the vacuity pre-seed from trivial_reason on the rule."""
    trivial = str(rule.get("trivial_reason") or "")
    if trivial in ("constant_rhs", "constant_lhs"):
        return "vacuous_in_snapshot"
    return "fires_normally"


def build_review_prompt(rule: dict, bundle: dict | None, parsed_runs: list[dict], *, config: Level2Config) -> str:
    """Build the standalone per-rule review prompt, with an evidence budget sized to how ambiguous the rule is."""
    n_runs = len(parsed_runs)
    measured = rule.get("measured_agreement_by_step") or {}
    axis = rule.get("disagreement_axis") or {}
    agreement_by_step_str = (
        json.dumps({str(k): round(v, 3) for k, v in measured.items()}) if measured else "(not yet measured)"
    )
    disagreement_step = axis.get("step", "?")
    modal_a = str(axis.get("modal_a") or "")
    modal_b = str(axis.get("modal_b") or "")

    # Choose the evidence budget per rule: trivial rules get a tiny bundle so
    # the freed tokens can be spent on ambiguous ones (budget reallocation, not inflation).
    agreement_overall = float(rule.get("agreement_overall") or 0.0)
    ambiguous = _is_ambiguous(rule, agreement_overall, rule.get("logical"), config)
    if ambiguous:
        prof_lim, samp_lim, tiers = 2400, 2800, ("residual", "boundary", "modal")
    else:
        prof_lim, samp_lim, tiers = 600, 400, ("modal",)

    return _REVIEW_TEMPLATE.format(
        domain=str(rule.get("domain_inferred") or "unknown"),
        rule_id=str(rule.get("rule_id") or ""),
        rule_type=str(rule.get("rule_type") or ""),
        family=str(rule.get("family") or rule.get("signal_source") or ""),
        table=str(rule.get("table") or ""),
        columns=json.dumps(rule.get("columns") or [], ensure_ascii=False),
        nl=str(rule.get("natural_language") or ""),
        pred=str(rule.get("formal_predicate") or ""),
        conf=f"{float(rule.get('confidence_score') or 0.0):.3f}",
        profiles=_compact_profiles(bundle, limit=prof_lim),
        samples=_compact_samples(bundle, limit=samp_lim, tiers=tiers),
        counterexamples=(_counterexamples(bundle) if ambiguous else ""),
        violation_summary=(_violation_summary(bundle, rule) if ambiguous else ""),
        n_runs=n_runs,
        per_step=_per_step_conclusions(parsed_runs),
        agreement_by_step=agreement_by_step_str,
        disagreement_step=disagreement_step,
        modal_a=modal_a,
        modal_b=modal_b,
        vacuity_hint=_vacuity_hint(rule),
    )


_REVIEW_TEMPLATE = """You are a senior data-quality reviewer preparing a mined data-quality rule for
human sign-off. Use your real-world domain knowledge. Output STRICTLY valid JSON
and nothing else (no markdown fences, no prose).

DOMAIN (auto-inferred from the data, not given): {domain}

RULE UNDER REVIEW:
  rule_id: {rule_id}
  type: {rule_type}    family: {family}
  table: {table}    columns: {columns}
  natural_language: {nl}
  formal_predicate: {pred}
  mined self-consistency confidence: {conf}

COLUMN PROFILES (the statistics the rule was mined from):
{profiles}

SAMPLE ROWS:
{samples}

COUNTEREXAMPLE ROWS (actual rows this rule would flag, with why):
{counterexamples}

VIOLATION SUMMARY (measured counts / support):
{violation_summary}

This rule was produced by {n_runs} INDEPENDENT reasoning runs. Here is what each
run concluded at each of the 8 reasoning steps:
{per_step}

Do THREE things:

A) AGREEMENT (measured, do NOT re-estimate) — The {n_runs} runs' per-step
   agreement has already been COMPUTED from the stored conclusions:
   {agreement_by_step}. The largest split is at step {disagreement_step}
   ({modal_a} vs {modal_b}). In ONE line, explain that split and state the
   precise decision it forces on the human reviewer (e.g. "choose HARD vs SOFT
   strictness", "confirm causal vs spurious"). Do not output your own per-step
   numbers — only the rationale.

B) LOGIC — Judge THREE independent things (a rule can be TRUE yet USELESS):
   B1 validity   : is this a logically valid real-world rule in this domain?
                   {{valid|invalid|uncertain}}. A statistically strong FD/DC can be
                   logically spurious (coincidence, reversed causality, sampling
                   artefact) — say so plainly.
   B2 utility    : if violated, would it plausibly flag a REAL data defect, or can
                   it never fire? {{high|medium|none}}.
   B3 vacuity    : does it hold only because a column is constant in this snapshot,
                   or is it a tautology? {{fires_normally|vacuous_in_snapshot|tautological}}.
                   A symbolic pre-check says vacuity={vacuity_hint}; confirm or override.
   One-line rationale covering all three.

C) CORRECTION — If the rule is wrong or imprecise versus real-world knowledge,
   correct it: you may fix the formal_predicate, the natural_language, and/or a
   numeric range ("corrected_range"). If it is already correct, set needed=false
   and leave the fields null.

OUTPUT (emit exactly this JSON object):
{{
  "agreement": {{"rationale": "..."}},
  "logic": {{"validity": "valid|invalid|uncertain", "utility": "high|medium|none", "vacuity": "fires_normally|vacuous_in_snapshot|tautological", "rationale": "..."}},
  "correction": {{"needed": false, "formal_predicate": null, "natural_language": null, "corrected_range": null, "rationale": "..."}}
}}"""  # noqa: E501


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, result))


def _verdict(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in _VALID_VERDICTS else "uncertain"


def parse_review(raw: str) -> dict:
    """Parse the oracle's review JSON into a normalised dict.

    On any failure, return a neutral, clearly marked record so the rule still flows through.
    """
    obj = _extract_json_object(_strip_fences(raw or ""))
    if not isinstance(obj, dict):
        return _neutral_review(parse_failed=True)

    agreement = obj.get("agreement") or {}
    logic = obj.get("logic") or {}
    correction = obj.get("correction") or {}
    needed = bool(correction.get("needed"))

    # Read the three-axis "validity"; a response carrying only a yes/no/uncertain
    # "verdict" maps through _LOGICAL_TO_VALIDITY instead.
    raw_validity = str(logic.get("validity") or "").lower()
    if raw_validity in _VALIDITY:
        validity = raw_validity
    else:
        validity = _LOGICAL_TO_VALIDITY.get(str(logic.get("verdict") or "").lower(), "uncertain")

    utility = _coerce(logic.get("utility"), _UTILITY, "high")
    vacuity = _coerce(logic.get("vacuity"), _VACUITY, "fires_normally")

    return {
        "parse_failed": False,
        "agreement_rationale": str(agreement.get("rationale") or ""),
        "validity": validity,
        "utility": utility,
        "vacuity": vacuity,
        "logical": _VALIDITY_TO_LOGICAL[validity],
        "logical_rationale": str(logic.get("rationale") or ""),
        "correction_needed": needed,
        "corrected_predicate": (
            str(correction.get("formal_predicate")) if needed and correction.get("formal_predicate") else None
        ),
        "corrected_natural_language": (
            str(correction.get("natural_language")) if needed and correction.get("natural_language") else None
        ),
        "corrected_range": (correction.get("corrected_range") if needed else None),
        "correction_rationale": str(correction.get("rationale") or ""),
    }


def _neutral_review(*, parse_failed: bool) -> dict:
    return {
        "parse_failed": parse_failed,
        "agreement_rationale": "",
        "validity": "uncertain",
        "utility": "high",
        "vacuity": "fires_normally",
        "logical": "uncertain",
        "logical_rationale": "review unavailable" if parse_failed else "",
        "correction_needed": False,
        "corrected_predicate": None,
        "corrected_natural_language": None,
        "corrected_range": None,
        "correction_rationale": "",
    }


def _lane_hint(rule: dict, review: dict) -> str:
    """Classify a rule into a lane-hint bucket.

    Returns one of:
      ""                    — executable, normal reading path
      "documentation"       — empty predicate by design (e.g. MOSTLY_NULL_DOC)
      "empty_predicate"     — blank predicate, not by design, not a parse failure
      "review_parse_failed" — oracle review failed to parse; surface for re-run
    """
    if review.get("parse_failed"):
        return "review_parse_failed"
    pred = str(rule.get("formal_predicate") or "").strip()
    if not pred:
        by_design = (
            bool((rule.get("evidence") or {}).get("non_executable_by_design"))
            or rule.get("rule_type") == "MOSTLY_NULL_DOC"
        )
        return "documentation" if by_design else "empty_predicate"
    return ""


_WS_RE = re.compile(r"\s+")
_PRED_NORM_RE = re.compile(r"['\"`]")


def _normalise_predicate(pred: str) -> str:
    """Whitespace- and quote-insensitive predicate normal form. Comparison only — not executable."""
    text = _PRED_NORM_RE.sub("", str(pred or "")).lower()
    return _WS_RE.sub(" ", text).strip()


def _dedup_content_key(rule: dict) -> tuple:
    """Semantic-content key: table + sorted columns + normalised predicate.

    Deliberately EXCLUDES signal_type / signal_source so an L0 and an L1
    restatement of the same constraint share a key. This is the difference from
    signals._dedup_key, which keys ON signal_type.
    """
    cols = tuple(sorted(str(c) for c in (rule.get("columns") or [])))
    return (str(rule.get("table") or ""), cols, _normalise_predicate(rule.get("formal_predicate")))  # pyright: ignore[reportArgumentType]


def dedup_review_candidates(rules: list[dict]) -> list[dict]:
    """Mark content-duplicate and L0/L1-restatement rules before oracle review.

    Phase 1 — exact-content collapse: group by _dedup_content_key; highest-
    confidence rule in each group is the representative; the rest get
    rule["duplicate_of"] = rep_id.

    Phase 2 — L0/L1 restatement subsumption: among Phase-1 representatives,
    group by (table, sorted(columns)); if a group mixes L0-sourced rules
    (l0_rule_id set) and L1-sourced rules, keep the higher-confidence one and
    set rule["subsumed_by"] = kept_id on the other. duplicate_of takes
    precedence — a rule carries at most one pointer.

    Rules are returned in their original order. Collapsed rules gain
    rule["_dedup_collapsed"] = True.  Nothing is removed.
    """
    # Phase 1 — exact-content collapse
    groups: dict = {}
    for r in rules:
        groups.setdefault(_dedup_content_key(r), []).append(r)

    for group in groups.values():
        if len(group) <= 1:
            continue
        rep = min(group, key=lambda r: (-float(r.get("confidence_score") or 0.0), str(r.get("rule_id") or "")))
        rep_id = str(rep.get("rule_id") or "")
        for r in group:
            if r is not rep:
                r["duplicate_of"] = rep_id
                r["_dedup_collapsed"] = True

    # Phase 2 — L0/L1 restatement subsumption (representatives only)
    col_groups: dict = {}
    for r in rules:
        if not r.get("duplicate_of"):
            key = (str(r.get("table") or ""), tuple(sorted(str(c) for c in (r.get("columns") or []))))
            col_groups.setdefault(key, []).append(r)

    for group in col_groups.values():
        if len(group) <= 1:
            continue
        l0 = [r for r in group if r.get("l0_rule_id")]
        l1 = [r for r in group if not r.get("l0_rule_id")]
        if not l0 or not l1:
            continue
        kept = min(l0 + l1, key=lambda r: (-float(r.get("confidence_score") or 0.0), str(r.get("rule_id") or "")))
        kept_id = str(kept.get("rule_id") or "")
        for r in l0 + l1:
            if r is not kept and not r.get("duplicate_of") and not r.get("subsumed_by"):
                r["subsumed_by"] = kept_id
                r["_dedup_collapsed"] = True

    return rules


def _merged_review(rule: dict, parsed_runs: list[dict]) -> dict:
    """Build a review dict from the per-run Step-9 consensus, with zero oracle calls."""
    valid_runs = [r for r in parsed_runs if not r.get("parsing_failure") and r.get("rows")]
    if not valid_runs:
        return _neutral_review(parse_failed=False)

    _VALID_V = frozenset({"valid", "invalid", "uncertain"})
    _VALID_U = frozenset({"high", "medium", "none"})
    _VALID_VAC = frozenset({"fires_normally", "vacuous_in_snapshot", "tautological"})

    def _field(runs: list[dict], key: str, default: str, allowed: frozenset) -> str:
        vals = [str(r.get(key) or "").lower() for r in runs]
        vals = [v for v in vals if v in allowed]
        if not vals:
            return default
        return _modal_value(vals)

    validity = _field(valid_runs, "validity", "uncertain", _VALID_V)
    utility = _field(valid_runs, "utility", "none", _VALID_U)
    vacuity = _field(valid_runs, "vacuity", "fires_normally", _VALID_VAC)

    # Correction: modal corrected predicate from runs that proposed one.
    corrections = [r.get("correction") or {} for r in valid_runs if (r.get("correction") or {}).get("needed")]
    corrected_pred = None
    corrected_nl = None
    corrected_range = None
    if corrections:
        preds = [str(c.get("formal_predicate") or "") for c in corrections]
        modal_pred = _modal_value(preds)
        chosen = next((c for c in corrections if c.get("formal_predicate") == modal_pred), corrections[0])
        corrected_pred = chosen.get("formal_predicate") or None
        corrected_nl = chosen.get("natural_language") or None
        corrected_range = chosen.get("corrected_range") or None

    correction_needed = bool(corrections)

    return {
        "parse_failed": False,
        "agreement_rationale": "",  # agreement is measured from the runs; no oracle explains it
        "validity": validity,
        "utility": utility,
        "vacuity": vacuity,
        "logical": _VALIDITY_TO_LOGICAL[validity],
        "logical_rationale": f"consensus from {len(valid_runs)} runs",
        "correction_needed": correction_needed,
        "corrected_predicate": corrected_pred,
        "corrected_natural_language": corrected_nl,
        "corrected_range": corrected_range,
        "correction_rationale": "",
    }


def review_rule(
    rule: dict, bundle: dict | None, parsed_runs: list[dict], llm: LLMAdapter, config: Level2Config
) -> dict:
    """Return a review dict for one rule.

    In 'merged' mode (the default) it reads the Step-9 consensus from ``parsed_runs``
    with zero oracle calls. In 'standalone' mode it issues one oracle call with the
    three-axis review prompt, whose evidence budget grows with how ambiguous the rule is.

    Under the default that budgeting never runs. Spend more evidence on ambiguous rules
    with the enriched second pass (``enable_second_pass``) instead, which re-runs them with
    a larger budget and counterexample rows.
    """
    if str(getattr(config, "review_mode", "merged") or "merged") != "standalone":
        return _merged_review(rule, parsed_runs)

    prompt = build_review_prompt(rule, bundle, parsed_runs, config=config)
    try:
        raw = llm.complete(
            prompt,
            model=config.oracle_model,
            temperature=config.temperature,
            reasoning="off",
            max_tokens=int(getattr(config, "oracle_max_tokens", 2048) or 2048),
        )
    except Exception as exc:  # network/gateway error — degrade this one rule
        review = _neutral_review(parse_failed=True)
        review["logical_rationale"] = f"review call failed: {exc}"
        return review
    return parse_review(raw)


def assemble_entry(rule: dict, review: dict, config: Level2Config) -> dict:
    """Merge a rule with its review into one human-review row.

    The corrected predicate/NL replace the originals in the visible fields; the
    originals are preserved under ``original_*`` for provenance. ``review_score`` is
    ``rank_score`` damped by the logic verdict; rules that are both low-confidence
    and judged illogical are flagged.
    """
    conf = float(rule.get("confidence_score") or 0.0)
    rank = float(rule.get("rank_score") or 0.0)

    # Three-axis routing. If the review has no "validity" field (some callers pass
    # a dict with "logical": "yes"/"no"/"uncertain"), derive validity from "logical".
    raw_validity = str(review.get("validity") or "").lower()
    if raw_validity in _VALIDITY:
        validity = raw_validity
    else:
        validity = _LOGICAL_TO_VALIDITY.get(str(review.get("logical") or "uncertain").lower(), "uncertain")
    utility = _coerce(review.get("utility"), _UTILITY, "high")
    vacuity = _coerce(review.get("vacuity"), _VACUITY, "fires_normally")
    verdict = _VALIDITY_TO_LOGICAL[validity]  # "yes" | "no" | "uncertain"

    corrected_pred = review.get("corrected_predicate")
    corrected_nl = review.get("corrected_natural_language")
    corrected = bool(
        review.get("correction_needed") and (corrected_pred or corrected_nl or review.get("corrected_range"))
    )

    orig_pred = str(rule.get("formal_predicate") or "")
    orig_nl = str(rule.get("natural_language") or "")

    low_conf = conf < float(config.conf_soft_low)
    illogical = verdict == "no"
    flagged = low_conf and illogical

    # Prefer measured agreement from Tab-CoT runs; fall back to review's value.
    measured = rule.get("measured_agreement_by_step") or {}
    if measured:
        agreement_overall = min(float(v) for v in measured.values())
        agreement_by_step = {str(k): float(v) for k, v in measured.items()}
    else:
        ao = review.get("agreement_overall")
        agreement_overall = float(ao if ao is not None else 1.0)
        agreement_by_step = {str(k): v for k, v in (review.get("agreement_by_step") or {}).items()}

    validity_factor = _VALIDITY_FACTOR.get(validity, 0.5)
    utility_factor = _UTILITY_FACTOR.get(utility, 0.7)
    vacuity_penalty = _VACUITY_PENALTY.get(vacuity, 0.0)
    utility_score = round(validity_factor * utility_factor * (1.0 - vacuity_penalty) * conf, 6)

    severity, severity_reason = taxonomy.severity_for_review(
        str(rule.get("rule_type") or "CONJECTURED"), validity, vacuity
    )

    lane_hint = _lane_hint(rule, review)
    non_executable = lane_hint in {"documentation", "empty_predicate", "review_parse_failed"}
    duplicate_of = rule.get("duplicate_of") or None
    subsumed_by_d1 = rule.get("subsumed_by") or None
    collapsed = bool(duplicate_of or subsumed_by_d1)
    lane = taxonomy.derive_lane(
        rule_type=str(rule.get("rule_type") or "CONJECTURED"),
        validity=validity,
        vacuity=vacuity,
        utility=utility,
        agreement_overall=agreement_overall,
        corrected=corrected,
        non_executable=non_executable,
        subsumed=collapsed,
    )

    disagreement_axis = rule.get("disagreement_axis") or {}
    review_score = round(rank * _LOGIC_FACTOR.get(verdict, 0.6), 6)

    flags: list[str] = []
    if illogical:
        flags.append("illogical")
    elif verdict == "uncertain":
        flags.append("logic-uncertain")
    if low_conf:
        flags.append("low-confidence")
    if corrected:
        flags.append("corrected")
    if duplicate_of:
        flags.append("duplicate")
    elif subsumed_by_d1:
        flags.append("subsumed")

    return {
        "rule_id": rule.get("rule_id"),
        "rule_type": rule.get("rule_type"),
        "lane": lane,
        "lane_hint": lane_hint,
        "duplicate_of": duplicate_of,
        "subsumed_by": subsumed_by_d1,
        "family": rule.get("family"),
        "table": rule.get("table"),
        "columns": rule.get("columns") or [],
        "confidence_score": rule.get("confidence_score"),
        "interestingness_score": rule.get("interestingness_score"),
        "rank_score": rule.get("rank_score"),
        "review_score": review_score,
        "utility_score": utility_score,
        "validity": validity,
        "utility": utility,
        "vacuity": vacuity,
        "severity": severity,
        "severity_reason": severity_reason,
        "logical": verdict,
        "logical_rationale": review.get("logical_rationale") or "",
        "corrected": corrected,
        "natural_language": corrected_nl or orig_nl,
        "formal_predicate": corrected_pred or orig_pred,
        "original_natural_language": orig_nl,
        "original_formal_predicate": orig_pred,
        "corrected_range": review.get("corrected_range"),
        "correction_rationale": review.get("correction_rationale") or "",
        "agreement_overall": agreement_overall,
        "agreement_by_step": agreement_by_step,
        "agreement_rationale": review.get("agreement_rationale") or "",
        "disagreement_axis": disagreement_axis,
        "review_status": "flagged" if flagged else "ok",
        "flags": flags,
        "tab_cot_reasoning_ref": rule.get("tab_cot_reasoning_ref"),
        "review_parse_failed": bool(review.get("parse_failed")),
    }


def build_review_list(
    rules: list[dict],
    runs_by_rule: dict[str, list[dict]],
    bundles_by_id: dict[str, dict],
    llm: LLMAdapter,
    config: Level2Config,
    *,
    on_progress: Callable[..., Any] | None = None,
) -> list[dict]:
    """Review every rule and return the sorted review list.

    Rules sort by lane (CONFIRMED, NEEDS_JUDGMENT, SUPPRESSED), then by descending
    utility_score and interestingness_score, then rule_id. No rule is removed.

    Content-duplicate and L0/L1-restatement rules are collapsed first:
    they receive a neutral review without an oracle call and land in SUPPRESSED.
    """
    rules = dedup_review_candidates(rules)

    def _process(rule: dict) -> dict:
        rule_id = str(rule.get("rule_id") or "")
        if rule.get("duplicate_of") or rule.get("subsumed_by"):
            review = _neutral_review(parse_failed=False)
        else:
            bundle_id = Path(str(rule.get("tab_cot_reasoning_ref") or "")).stem
            bundle = bundles_by_id.get(bundle_id)
            parsed_runs = runs_by_rule.get(rule_id) or runs_by_rule.get(bundle_id) or []
            review = review_rule(rule, bundle, parsed_runs, llm, config)
        return assemble_entry(rule, review, config)

    def _notify(done: int, rule_id: str) -> None:
        if on_progress is not None:
            try:
                on_progress(done, total, rule_id)
            except Exception:
                pass

    # Assemble merged-mode reviews sequentially: they make no oracle call, so threads
    # would add only overhead. Fan standalone oracle calls out across max_workers threads.
    merged_mode = str(getattr(config, "review_mode", "merged") or "merged") != "standalone"
    total = len(rules)
    workers = 1 if merged_mode else max(1, int(getattr(config, "max_workers", 1) or 1))
    entries: list[dict] = []
    if workers <= 1:
        for index, rule in enumerate(rules, start=1):
            entries.append(_process(rule))
            _notify(index, str(rule.get("rule_id") or ""))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_process, rule): rule for rule in rules}
            done = 0
            for future in as_completed(futures):
                entries.append(future.result())
                done += 1
                _notify(done, str(futures[future].get("rule_id") or ""))

    entries.sort(
        key=lambda entry: (
            _LANE_ORDER.get(str(entry.get("lane") or "NEEDS_JUDGMENT"), 1),  # lane first
            -float(entry.get("utility_score") or 0.0),  # then utility
            -float(entry.get("interestingness_score") or 0.0),  # tie-break only
            str(entry.get("rule_id") or ""),  # final determinism
        )
    )
    for position, entry in enumerate(entries, start=1):
        entry["review_rank"] = position
    return entries
