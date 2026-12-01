# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Cross-run review memory for the Human Review stage.

Persists human verdicts keyed by a stable signature (table, sorted(columns), family,
trivial_reason) so that rules rejected on run t are pre-suppressed on run t+1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from verity_builder.level2.schemas import ARTEFACT_L2_REVIEW_MEMORY

_SCHEMA_VERSION = "l2_review_memory/1.0"


def signature(entry: dict) -> str:
    """Return a stable JSON key for `entry` that is invariant across re-index runs."""
    table = str(entry.get("table") or "")
    cols = tuple(sorted(str(c) for c in (entry.get("columns") or [])))
    family = str(entry.get("family") or entry.get("signal_source") or "")
    trivial = str(entry.get("trivial_reason") or "")
    return json.dumps([table, list(cols), family, trivial], ensure_ascii=False)


def load_memory(source: Any) -> dict:
    """Load memory from a file path, ArtifactRepository run_dir, or Path.

    Returns an empty memory dict when the file does not exist or is unreadable.
    """
    path = _resolve_path(source)
    if path is None:
        return _empty_memory()
    if path.is_dir():
        path = path / ARTEFACT_L2_REVIEW_MEMORY
    if not path.exists():
        return _empty_memory()
    try:
        doc = json.loads(path.read_text())
        if not isinstance(doc, dict):
            return _empty_memory()
        entries = doc.get("entries")
        if not isinstance(entries, dict):
            return _empty_memory()
        return {
            "schema_version": str(doc.get("schema_version") or _SCHEMA_VERSION),
            "entries": {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)},
        }
    except Exception:
        return _empty_memory()


def record_verdicts(
    mem: dict,
    review_rows: list[dict],
    included: dict[str, bool],
    *,
    date: str,
) -> dict:
    """Merge verdicts from this seal into `mem` (additive — never removes prior entries).

    Args:
        mem: existing memory dict (modified in-place and returned).
        review_rows: full list of review entries (each carries table/columns/family etc.).
        included: maps rule_id → bool (True = kept, False = dropped/rejected).
        date: ISO date string for the seal (e.g. "2026-06-26").

    Returns the updated memory dict.
    """
    entries = mem.setdefault("entries", {})
    for row in review_rows:
        sig = signature(row)
        rule_id = str(row.get("rule_id") or "")
        kept = bool(included.get(rule_id, True))
        verdict = "kept" if kept else "rejected"
        prior = entries.get(sig) or {}
        n_seen = int(prior.get("n_runs_seen") or 0) + 1
        updated: dict[str, Any] = {
            "last_verdict": verdict,
            "correction": row.get("corrected_predicate") or row.get("correction") or prior.get("correction"),
            "last_seen_rule_id": rule_id,
            "n_runs_seen": n_seen,
        }
        if verdict == "rejected":
            updated["rejected_on"] = date
        else:
            # Preserve prior rejected_on for audit if re-promoted
            if "rejected_on" in prior:
                updated["rejected_on"] = prior["rejected_on"]
        entries[sig] = updated
    return mem


def lookup(mem: dict, entry: dict) -> dict | None:
    """Return the memory record for `entry` by stable signature, or None."""
    sig = signature(entry)
    return (mem.get("entries") or {}).get(sig)


def write_memory(run_dir: Any, mem: dict, *, repo: Any = None) -> None:
    """Serialise `mem` to `l2_review_memory.json` in `run_dir`.

    If `repo` is given, also register the file with `repo.put`.
    """
    path = _resolve_path(run_dir)
    if path is None:
        return
    if path.is_file():
        path = path.parent
    out = path / ARTEFACT_L2_REVIEW_MEMORY
    doc = {
        "schema_version": str(mem.get("schema_version") or _SCHEMA_VERSION),
        "entries": mem.get("entries") or {},
    }
    out.write_text(json.dumps(doc, indent=2, sort_keys=False, ensure_ascii=False))
    if repo is not None:
        try:
            repo.put(out, namespace="l2_review_memory", version=_SCHEMA_VERSION)
        except Exception:
            pass


def clear_memory(run_dir: Any, *, repo: Any = None) -> None:
    """Write an empty entries dict to the memory file (auditable; file is not deleted)."""
    existing = load_memory(run_dir)
    existing["entries"] = {}
    write_memory(run_dir, existing, repo=repo)


def _empty_memory() -> dict:
    return {"schema_version": _SCHEMA_VERSION, "entries": {}}


def _resolve_path(source: Any) -> Path | None:
    if source is None:
        return None
    if isinstance(source, Path):
        return source
    if isinstance(source, str):
        return Path(source)
    # ArtifactRepository-like: has a .root attribute
    root = getattr(source, "root", None)
    if root is not None:
        return Path(root)
    return None
