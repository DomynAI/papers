# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""The authoring loop: natural-language request → draft → structured diff.

The formalisation is provisional. The assistant proposes a predicate; the diff
shows exactly what changed, in prose and in the five structured fields; and the
reviewer can edit any field directly, which invalidates the preview and sends the
rule back to "formalization pending". Nothing here approves anything.
"""

from __future__ import annotations

import difflib
import html
import json
import re
from typing import TYPE_CHECKING, Any

from verity_builder.level2 import authoring as l2authoring
from verity_builder.level2.schemas import Level2Config
from verity_web import config, structured
from verity_web.repo import read_json

if TYPE_CHECKING:
    from verity_builder.llm.client import LLMClient
    from verity_web.adapters import Candidate
    from verity_web.reviewlog import Draft

_WORD = re.compile(r"\s+|\w+|[^\w\s]")

#: Recorded responses for ``--demo``, keyed on the request text. Live LLM calls on
#: conference wifi are the most common demo failure.
_DEMO_STUBS_NAME = "demo_formalizations.json"


def _llm(settings: dict) -> tuple[_Adapter, Level2Config]:
    """An adapter over the same gateway client the Level-2 stage uses."""
    from verity_builder.llm.client import LLMClient

    client = LLMClient(base_url=settings["endpoint"], api_key=settings["api_key"], model=settings["model"])
    cfg = Level2Config(
        oracle_model=settings["model"],
        temperature=float(settings["temperature"]),
        max_workers=1,
    )
    return _Adapter(client, cfg.temperature), cfg


class _Adapter:
    """The gateway client behind the ``complete`` call the Level 2 authoring functions make.

    It mirrors ``level2.runner.ProductionLLMAdapter``.
    """

    def __init__(self, client: LLMClient, default_temperature: float) -> None:
        self._client = client
        self._temperature = default_temperature

    def complete(self, prompt: str, *, model: str, temperature: float | None = None, **kwargs: Any) -> str:
        """One completion, at the adapter's default temperature unless one is given."""
        return self._client.complete(
            prompt,
            model=model,
            temperature=self._temperature if temperature is None else temperature,
            **kwargs,
        )


def _demo_stub(run_id: str, request: str) -> dict | None:
    stubs = read_json(config.RUNS_ROOT / run_id / _DEMO_STUBS_NAME, default=None)
    if not isinstance(stubs, dict):
        return None
    key = " ".join(request.lower().split())
    hit = stubs.get(key)
    return dict(hit) if isinstance(hit, dict) else None


def _record_demo_stub(run_id: str, request: str, draft: dict) -> None:
    """Cache a live formalisation so the same request replays deterministically."""
    path = config.RUNS_ROOT / run_id / _DEMO_STUBS_NAME
    stubs = read_json(path, default={}) or {}
    stubs[" ".join(request.lower().split())] = draft
    try:
        path.write_text(json.dumps(stubs, indent=2, ensure_ascii=False))
    except Exception:
        pass


def _context(run_id: str, table: str, columns: list[str]) -> dict:
    """Domain, available columns, and per-column profiles — as stage 6 builds it."""
    run_dir = config.RUNS_ROOT / run_id
    pack = read_json(run_dir / "01_profiling_pack.json", default={}) or {}
    meta = read_json(run_dir / "07_l2_meta.json", default={}) or {}
    tdata = (pack.get("tables") or {}).get(str(table)) or {}
    all_columns = (tdata.get("structural") or {}).get("columns") or {}
    profiles = {}
    for column in columns or []:
        cdata = all_columns.get(column)
        if not cdata:
            continue
        profiles[column] = {
            "inferred_semantic_type": cdata.get("inferred_semantic_type"),
            "null_rate": cdata.get("null_rate"),
            "distinct_count": cdata.get("distinct_count"),
            "distributional": cdata.get("distributional"),
        }
    return {
        "domain": str(meta.get("domain_inferred") or "unknown"),
        "table": str(table or ""),
        "available_columns": sorted(all_columns.keys()),
        "profiles": profiles,
    }


def columns_for(run_id: str, table: str) -> list[str]:
    """Sorted column names of ``table`` from the run's profiling pack."""
    pack = read_json(config.RUNS_ROOT / run_id / "01_profiling_pack.json", default={}) or {}
    tdata = (pack.get("tables") or {}).get(str(table)) or {}
    return sorted(((tdata.get("structural") or {}).get("columns") or {}).keys())


def draft(run_id: str, request: str, *, rule: dict | None, table: str, columns: list[str]) -> dict:
    """Ask the assistant to formalise a request. Returns a draft, never a commitment.

    On any gateway failure the underlying helpers return a parse-failed draft with
    the reason in ``rationale``, so the reviewer can still author by hand.
    """
    stub = _demo_stub(run_id, request)
    if stub is not None:
        return {**stub, "source": "recorded"}

    if config.DEMO_MODE:
        return {
            "formal_predicate": str((rule or {}).get("formal_predicate") or ""),
            "natural_language": str((rule or {}).get("natural_language") or ""),
            "columns": list(columns),
            "table": table,
            "rationale": (
                "Demo mode is on and no recorded formalization matches this request. Edit the fields by hand."
            ),
            "parse_failed": True,
            "source": "demo",
        }

    settings = config.llm_settings()
    if not settings["api_key"]:
        return {
            "formal_predicate": str((rule or {}).get("formal_predicate") or ""),
            "natural_language": str((rule or {}).get("natural_language") or ""),
            "columns": list(columns),
            "table": table,
            "rationale": (
                "No oracle API key is configured (VERITY_LLM_API_KEY), so no formalization was "
                "attempted. Edit the fields by hand."
            ),
            "parse_failed": True,
            "source": "unavailable",
        }

    try:
        adapter, cfg = _llm(settings)
    except Exception as exc:
        return {
            "formal_predicate": str((rule or {}).get("formal_predicate") or ""),
            "natural_language": str((rule or {}).get("natural_language") or ""),
            "columns": list(columns),
            "table": table,
            "rationale": f"Could not reach the oracle: {exc}",
            "parse_failed": True,
            "source": "error",
        }

    context = _context(run_id, table, columns or (rule or {}).get("columns") or [])
    if rule:
        result = l2authoring.revise_rule_from_nl(rule, request, context=context, llm=adapter, config=cfg)  # pyright: ignore[reportArgumentType]
    else:
        result = l2authoring.synthesize_rule_from_nl(request, context=context, llm=adapter, config=cfg)  # pyright: ignore[reportArgumentType]
    result.setdefault("table", table)
    if not result.get("columns") and columns:
        result["columns"] = list(columns)
    result["source"] = "oracle"
    if not result.get("parse_failed"):
        _record_demo_stub(run_id, request, {k: v for k, v in result.items() if k != "source"})
    return result


def nl_diff(old: str, new: str) -> tuple[str, str]:
    """``(old_html, new_html)`` with removed and added spans marked.

    Word-level, so the reviewer sees which clause moved rather than a wall of
    changed text.
    """
    a = _WORD.findall(old or "")
    b = _WORD.findall(new or "")
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    old_parts, new_parts = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        left = html.escape("".join(a[i1:i2]))
        right = html.escape("".join(b[j1:j2]))
        if tag == "equal":
            old_parts.append(left)
            new_parts.append(right)
        elif tag == "delete":
            old_parts.append(f"<del>{left}</del>")
        elif tag == "insert":
            new_parts.append(f"<ins>{right}</ins>")
        else:
            old_parts.append(f"<del>{left}</del>")
            new_parts.append(f"<ins>{right}</ins>")
    return "".join(old_parts), "".join(new_parts)


def structured_diff(before: structured.StructuredForm, after: structured.StructuredForm) -> list[dict]:
    """Five rows: key, the old value when it changed, and the editable new value.

    ``settable`` says whether a substitution can move this field on its own. The
    other rows are read-only readings of the predicate: offering an input and a Set
    button for a field that is always refused reads as a broken control.
    """
    rows = []
    for key in ("columns", "scope", "operator", "threshold", "negation"):
        old = getattr(before, key, None)
        new = getattr(after, key, None)
        changed = old != new
        rows.append(
            {
                "key": key,
                "old": old if changed else None,
                "new": new,
                "changed": changed,
                "settable": key in structured.SETTABLE_FIELDS,
            }
        )
    return rows


def rule_for_preview(candidate: Candidate, draft_state: Draft | None) -> dict:
    """The rule dict the execution engine expects, with the draft applied."""
    predicate = candidate.predicate
    natural_language = candidate.natural_language
    columns = list(candidate.columns)
    table = candidate.table
    if draft_state is not None:
        predicate = draft_state.predicate or predicate
        natural_language = draft_state.natural_language or natural_language
        columns = list(draft_state.columns) or columns
        table = draft_state.table or table
    return {
        "rule_id": candidate.rule_id,
        "table": table,
        "columns": columns,
        "rule_type": str(candidate.raw.get("rule_type") or ""),
        "formal_predicate": predicate,
        "natural_language": natural_language,
    }
