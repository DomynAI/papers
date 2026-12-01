# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Sealing: assembly, the blocking list, the manifest, and the commit.

The seal is an organisational commitment, not a claim of correctness. Two things
follow from that in code:

* It is **blocked** while anything is unresolved, previewed-and-failed, or edited
  without re-approval — and the blocking list says which, per row.
* It writes ``07_l2_sealed_rule_pack.json`` in exactly the shape stages 7 to 8 read,
  so Rule Execution and Export keep working against the pack this interface
  seals. The richer record (manifest, predicate hashes, version history) lives
  beside it in ``review_seals/``.
"""

from __future__ import annotations

import json

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.level2 import memory as l2memory
from verity_builder.level2.schemas import ARTEFACT_L2_SEALED_PACK
from verity_web import adapters, config, reviewlog
from verity_web.repo import get_repo

#: The schema the execution engine reads.
SEALED_SCHEMA_VERSION = "l2_sealed_rule_pack/1.0"


def assemble(ws: adapters.Workspace, state: reviewlog.ReviewState) -> list[dict]:
    """The rules a seal would contain, in reading order.

    Kept candidates enter as reviewed; modified ones enter with the reviewer's
    approved form; reviewer-added rules enter last. Nothing enters implicitly —
    a candidate with no verdict is not in the pack, it is in the blocking list.
    """
    rules: list[dict] = []
    for candidate in ws.candidates:
        action = state.action_of(candidate.rule_id)
        if action not in ("keep", "modify"):
            continue
        draft = state.draft_of(candidate.rule_id)
        modified = action == "modify" and draft is not None
        # ``modified`` implies ``draft is not None``; pyright cannot see that through the flag.
        predicate = (draft.predicate if modified else candidate.predicate) or ""  # pyright: ignore[reportOptionalMemberAccess]
        natural_language = (draft.natural_language if modified else candidate.natural_language) or ""  # pyright: ignore[reportOptionalMemberAccess]
        rules.append(
            {
                "rule_id": candidate.rule_id,
                "source": "modified" if modified else "reviewed",
                "table": (draft.table if modified and draft.table else candidate.table) or "",  # pyright: ignore[reportOptionalMemberAccess]
                "columns": list(draft.columns) if modified and draft.columns else list(candidate.columns),  # pyright: ignore[reportOptionalMemberAccess]
                "formal_predicate": predicate,
                "natural_language": natural_language,
                "rule_type": str(candidate.raw.get("rule_type") or ""),
                "signal_source": str(candidate.raw.get("family") or candidate.family or ""),
                "logical": candidate.raw.get("logical"),
                "corrected": bool(modified or candidate.corrected),
            }
        )

    for rule_id in state.additions:
        draft = state.draft_of(rule_id)
        if draft is None or state.action_of(rule_id) != "modify":
            continue
        rules.append(
            {
                "rule_id": rule_id,
                "source": "added",
                "table": draft.table or ws.table_id,
                "columns": list(draft.columns),
                "formal_predicate": draft.predicate or "",
                "natural_language": draft.natural_language or "",
                "rule_type": "SOFT_EXPECTATION",
                "signal_source": "HUMAN",
                "logical": "yes",
                "corrected": False,
            }
        )
    return rules


def counts(rules: list[dict]) -> dict[str, int]:
    """Count kept, modified and added rules. The caller counts rejected candidates."""
    out = {"kept": 0, "modified": 0, "added": 0}
    for rule in rules:
        if rule["source"] == "reviewed":
            out["kept"] += 1
        elif rule["source"] == "modified":
            out["modified"] += 1
        else:
            out["added"] += 1
    return out


def blocking_list(ws: adapters.Workspace, state: reviewlog.ReviewState) -> list[dict]:
    """What stands between the reviewer and a seal. Each row says why."""
    blocking: list[dict] = []

    for candidate in ws.candidates:
        lane = state.lane_overrides.get(candidate.rule_id) or candidate.lane
        action = state.action_of(candidate.rule_id)

        # Suppressed candidates need no verdict: leaving them suppressed *is* the
        # decision, and they stay promotable. Everything else must be resolved.
        if not action and lane != "SUPPRESSED":
            blocking.append(
                {
                    "rule_id": candidate.rule_id,
                    "why": "unresolved — no verdict recorded",
                    "lane": lane,
                }
            )
            continue

        if action == "modify":
            draft = state.draft_of(candidate.rule_id)
            if draft is None:
                blocking.append(
                    {
                        "rule_id": candidate.rule_id,
                        "why": "marked modified but its draft was discarded",
                        "lane": lane,
                    }
                )
            elif not state.can_approve(candidate.rule_id):
                preview = state.preview_of(candidate.rule_id)
                if preview is None:
                    why = "edited, but no preview has been executed on this predicate version"
                else:
                    why = "the predicate changed after its preview — the preview is stale"
                blocking.append({"rule_id": candidate.rule_id, "why": why, "lane": lane})
            elif not state.is_approved(candidate.rule_id):
                blocking.append(
                    {
                        "rule_id": candidate.rule_id,
                        "why": "previewed but its executable form is not approved",
                        "lane": lane,
                    }
                )

    for rule_id in state.additions:
        if not state.is_approved(rule_id):
            blocking.append(
                {
                    "rule_id": rule_id,
                    "why": "reviewer-added rule whose executable form is not approved",
                    "lane": "added",
                }
            )

    return blocking


def manifest(rules: list[dict], state: reviewlog.ReviewState | None = None) -> list[dict]:
    """Included rule versions with their predicate hashes.

    The hash is the rule's identity: two rules with identical prose but a
    different operator, threshold, direction, or negation hash differently and are
    treated as distinct.

    ``unverified`` marks a rule the reviewer approved on judgment alone, because the
    engine could not run its predicate against this snapshot. The seal is a record
    of what was decided, so it has to distinguish that from a previewed rule.
    """
    from verity_web import structured

    out = []
    for rule in rules:
        form = structured.parse_predicate_only(rule["formal_predicate"])
        form.columns = ", ".join(rule["columns"]) or None
        out.append(
            {
                "rule_id": rule["rule_id"],
                "source": rule["source"],
                "predicate_hash": reviewlog.predicate_hash(rule["formal_predicate"]),
                "predicate": rule["formal_predicate"],
                "structured": form.to_dict(),
                "unverified": bool(state and state.approved_without_evidence(rule["rule_id"])),
            }
        )
    return out


def _seal_doc(rules: list[dict]) -> dict:
    """The sealed-pack shape Rule Execution and Export consume."""
    return {
        "schema_version": SEALED_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "sealed": True,
        "n_rules": len(rules),
        "counts_by_source": {
            source: sum(1 for r in rules if r["source"] == source) for source in sorted({r["source"] for r in rules})
        },
        "rules": rules,
    }


def commit(run_id: str, ws: adapters.Workspace, state: reviewlog.ReviewState) -> tuple[int, int]:
    """Write the sealed pack, the versioned record, and the cross-run memory.

    Returns ``(seal_version, n_rules)``.
    """
    rules = assemble(ws, state)
    if not rules:
        raise ValueError("Nothing is kept, so there is nothing to seal.")

    run_dir = config.RUNS_ROOT / run_id
    doc = _seal_doc(rules)
    path = run_dir / ARTEFACT_L2_SEALED_PACK
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))

    repo = get_repo()
    try:
        repo.put(run_id, "stage_l2", ARTEFACT_L2_SEALED_PACK, path.read_bytes(), schema_version=SEALED_SCHEMA_VERSION)
    except Exception:
        try:
            repo.delete_artifact(run_id, "stage_l2", ARTEFACT_L2_SEALED_PACK)
            repo.put(
                run_id, "stage_l2", ARTEFACT_L2_SEALED_PACK, path.read_bytes(), schema_version=SEALED_SCHEMA_VERSION
            )
        except Exception:
            pass

    # Cross-run memory: this run's verdicts become the next run's defaults.
    included = {r["rule_id"] for r in rules}
    entries = [c.raw for c in ws.candidates]
    included_map = {str(e.get("rule_id") or ""): (str(e.get("rule_id") or "") in included) for e in entries}
    memory = l2memory.load_memory(run_dir)
    from datetime import date

    l2memory.record_verdicts(memory, entries, included_map, date=date.today().isoformat())
    l2memory.write_memory(run_dir, memory, repo=repo)

    version = reviewlog.write_seal(
        run_id,
        {
            "run_id": run_id,
            "pipeline_version": PIPELINE_VERSION,
            "snapshot": ws.table_id,
            "n_rules": len(rules),
            "counts": counts(rules),
            "rejected": sum(1 for c in ws.candidates if state.action_of(c.rule_id) == "reject"),
            "rules": manifest(rules, state),
            "unverified": sum(1 for r in rules if state.approved_without_evidence(r["rule_id"])),
            "n_events": state.n_events,
        },
    )
    reviewlog.append(run_id, "seal", version=version, n_rules=len(rules))
    adapters.load_workspace(run_id, force=True)
    return version, len(rules)


def _clear_sealed_flag(run_id: str) -> None:
    path = config.RUNS_ROOT / run_id / ARTEFACT_L2_SEALED_PACK
    if path.exists():
        try:
            doc = json.loads(path.read_text())
            doc["sealed"] = False
            path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
        except Exception:
            pass


def reopen(run_id: str) -> None:
    """Reopen for editing. The sealed file is kept; only its flag is cleared."""
    _clear_sealed_flag(run_id)
    reviewlog.append(run_id, "reopen")


def reset(run_id: str) -> None:
    """Unseal and discard the review: back to the mined lanes, nothing decided.

    For when the data or the quality requirements moved and the previous pass no
    longer applies. This is not an undo of the seal — ``reopen`` is that. Every
    verdict, draft, preview, and reviewer-added rule goes, so the reviewer starts
    from what the pipeline mined.

    The log is not rewritten: a ``reset_review`` event is appended and the reducer
    treats it as a cut. Sealed versions in ``review_seals/`` are kept, so what was
    committed before remains inspectable.
    """
    _clear_sealed_flag(run_id)
    reviewlog.append(run_id, "reset_review")
