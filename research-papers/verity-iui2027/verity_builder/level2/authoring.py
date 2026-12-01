# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2 — review-time NL→rule authoring for the human-review tab.

Like :mod:`verity_builder.level2.review`, this is a *post-hoc* layer the app
invokes once a catalog exists (``verity_web/authoring.py``); it is **not**
part of the deterministic ``synthesize_level2`` pipeline. It turns a human's
free-text instruction into a structured, executable rule using the same injected
``LLMAdapter`` contract:

- :func:`synthesize_rule_from_nl` — author a brand-new rule from a natural-language
  description (one oracle call).
- :func:`revise_rule_from_nl` — rewrite an existing rule's predicate / statement
  from a natural-language instruction, seeded with the current rule so the model
  edits rather than invents.

Both return a normalised dict — ``{formal_predicate, natural_language, columns,
table, family, signal_source, rule_type, rationale, parse_failed}`` — and degrade
tolerantly (a malformed completion never raises; it returns a clearly-marked,
neutral record so the UI stays alive and the human can hand-edit the fields).
"""

from __future__ import annotations

import json
from typing import Any

from verity_builder.level2.schemas import Level2Config, LLMAdapter
from verity_builder.level2.tabcot import _extract_json_object, _strip_fences

# The L0-style rule-type vocabulary the orchestrator understands when labelling
# rule violations. Surfaced to the oracle so it picks a compatible value.
_RULE_TYPE_VOCAB = (
    "FD",
    "RANGE",
    "ORDERING",
    "NOT_NULL",
    "FORMAT_VALID",
    "UNIQUE",
    "FOREIGN_KEY",
    "CARDINALITY_AT_MOST",
    "IN_DOMAIN",
)
_SIGNAL_SOURCE_VOCAB = (
    "FD",
    "AFD",
    "PFD",
    "DC",
    "CFD",
    "RANGE",
    "ORDERING",
    "COMPLETENESS",
    "FORMAT",
    "UNIQUENESS",
    "REFERENTIAL",
    "CARDINALITY",
)


def _columns_block(context: dict) -> str:
    cols = context.get("available_columns") or []
    if not cols:
        return "(column list unavailable — infer column names from the instruction)"
    text = json.dumps(list(cols), ensure_ascii=False)
    return text if len(text) <= 2000 else text[:2000] + " …(truncated)"


def _profiles_block(context: dict, limit: int = 1600) -> str:
    profiles = context.get("profiles") or {}
    if not profiles:
        return "(profiles unavailable)"
    text = json.dumps(profiles, ensure_ascii=False, default=str, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + " …(truncated)"


_OUTPUT_SPEC = """OUTPUT (emit EXACTLY this JSON object and NOTHING else — no markdown fences, no prose):
{{
  "formal_predicate": "<executable SQL/Python boolean assertion that HOLDS for valid rows>",
  "natural_language": "<one-sentence human-readable statement of the rule>",
  "columns": ["<column>", ...],
  "table": "<table id>",
  "signal_source": "<one of: {sources}>",
  "rule_type": "<one of: {rule_types}>",
  "rationale": "<one line: why this predicate captures the instruction>"
}}"""


_SYNTHESIZE_TEMPLATE = """You are a senior data-quality engineer. A human reviewer has described a NEW
data-quality rule in plain language. Turn it into a precise, executable rule.
Use only the columns that exist in the dataset. The formal_predicate must be a
boolean expression that is TRUE for rows that SATISFY the rule (so a violation is
when it is False).

DOMAIN (auto-inferred from the data): {domain}
TABLE: {table}
AVAILABLE COLUMNS: {columns}
COLUMN PROFILES (statistics, may be partial):
{profiles}

HUMAN INSTRUCTION (the rule to author):
{nl}

{output_spec}"""


_REVISE_TEMPLATE = """You are a senior data-quality engineer. A human reviewer wants to MODIFY an
existing mined data-quality rule. Apply their instruction and return the updated
rule. Keep it executable and grounded in the real columns. The formal_predicate
must be TRUE for rows that SATISFY the rule (a violation is when it is False).

DOMAIN (auto-inferred from the data): {domain}
TABLE: {table}
AVAILABLE COLUMNS: {columns}
COLUMN PROFILES (statistics, may be partial):
{profiles}

EXISTING RULE:
  natural_language: {orig_nl}
  formal_predicate: {orig_pred}
  columns: {orig_columns}
  rule_type: {orig_rule_type}    signal_source: {orig_source}

HUMAN MODIFICATION INSTRUCTION:
{nl}

{output_spec}"""


def build_synthesize_prompt(nl: str, context: dict) -> str:
    """Build the prompt that drafts a new rule from a natural-language request."""
    return _SYNTHESIZE_TEMPLATE.format(
        domain=str(context.get("domain") or "unknown"),
        table=str(context.get("table") or ""),
        columns=_columns_block(context),
        profiles=_profiles_block(context),
        nl=str(nl or "").strip() or "(no instruction provided)",
        output_spec=_OUTPUT_SPEC.format(
            sources=", ".join(_SIGNAL_SOURCE_VOCAB),
            rule_types=", ".join(_RULE_TYPE_VOCAB),
        ),
    )


def build_revise_prompt(rule: dict, nl: str, context: dict) -> str:
    """Build the prompt that revises an existing rule from a natural-language request."""
    return _REVISE_TEMPLATE.format(
        domain=str(context.get("domain") or "unknown"),
        table=str(rule.get("table") or context.get("table") or ""),
        columns=_columns_block(context),
        profiles=_profiles_block(context),
        orig_nl=str(rule.get("natural_language") or ""),
        orig_pred=str(rule.get("formal_predicate") or ""),
        orig_columns=json.dumps(rule.get("columns") or [], ensure_ascii=False),
        orig_rule_type=str(rule.get("rule_type") or ""),
        orig_source=str(rule.get("signal_source") or rule.get("family") or ""),
        nl=str(nl or "").strip() or "(no instruction provided)",
        output_spec=_OUTPUT_SPEC.format(
            sources=", ".join(_SIGNAL_SOURCE_VOCAB),
            rule_types=", ".join(_RULE_TYPE_VOCAB),
        ),
    )


def _as_columns(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _coerce(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or "").strip().upper()
    return text if text in allowed else default


def parse_rule(raw: str, *, fallback: dict | None = None) -> dict:
    """Parse the oracle's rule JSON into a normalised dict.

    On failure, return a neutral record (seeded from ``fallback`` when given) marked ``parse_failed``.
    """
    fallback = fallback or {}
    obj = _extract_json_object(_strip_fences(raw or ""))
    if not isinstance(obj, dict):
        return {
            "formal_predicate": str(fallback.get("formal_predicate") or ""),
            "natural_language": str(fallback.get("natural_language") or ""),
            "columns": list(fallback.get("columns") or []),
            "table": str(fallback.get("table") or ""),
            "signal_source": str(fallback.get("signal_source") or fallback.get("family") or ""),
            "rule_type": str(fallback.get("rule_type") or ""),
            "rationale": "",
            "parse_failed": True,
        }
    columns = _as_columns(obj.get("columns")) or list(fallback.get("columns") or [])
    return {
        "formal_predicate": str(obj.get("formal_predicate") or fallback.get("formal_predicate") or "").strip(),
        "natural_language": str(obj.get("natural_language") or fallback.get("natural_language") or "").strip(),
        "columns": columns,
        "table": str(obj.get("table") or fallback.get("table") or "").strip(),
        "signal_source": _coerce(
            obj.get("signal_source"),
            _SIGNAL_SOURCE_VOCAB,
            str(fallback.get("signal_source") or "FD"),
        ),
        "rule_type": _coerce(
            obj.get("rule_type"),
            _RULE_TYPE_VOCAB,
            str(fallback.get("rule_type") or "FD"),
        ),
        "rationale": str(obj.get("rationale") or "").strip(),
        "parse_failed": False,
    }


def _complete(prompt: str, llm: LLMAdapter, config: Level2Config) -> str:
    return llm.complete(
        prompt,
        model=config.oracle_model,
        temperature=config.temperature,
        reasoning="off",
        max_tokens=int(getattr(config, "oracle_max_tokens", 2048) or 2048),
    )


def synthesize_rule_from_nl(nl: str, *, context: dict, llm: LLMAdapter, config: Level2Config) -> dict:
    """Author a new rule from a natural-language description (one oracle call)."""
    prompt = build_synthesize_prompt(nl, context)
    fallback = {"table": context.get("table") or ""}
    try:
        raw = _complete(prompt, llm, config)
    except Exception as exc:  # network/gateway error — degrade, let the human edit
        result = parse_rule("", fallback=fallback)
        result["rationale"] = f"synthesis call failed: {exc}"
        return result
    return parse_rule(raw, fallback=fallback)


def revise_rule_from_nl(rule: dict, nl: str, *, context: dict, llm: LLMAdapter, config: Level2Config) -> dict:
    """Rewrite an existing rule from a natural-language instruction (one oracle call)."""
    prompt = build_revise_prompt(rule, nl, context)
    try:
        raw = _complete(prompt, llm, config)
    except Exception as exc:
        result = parse_rule("", fallback=rule)
        result["rationale"] = f"revision call failed: {exc}"
        return result
    return parse_rule(raw, fallback=rule)
