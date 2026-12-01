# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Per-stage state for the resume banner and the pipeline screen.

Each stage is ``not started``, ``running``, ``sealed``, ``invalidated`` or
``failed``. The resume banner names the stages reused, and each invalidated stage
names its cause: resuming without a visible reason is the "resumability false
confidence" failure mode the paper names.

State is derived from the artefacts on disk plus the background-task status file,
never from session state, so a restarted server reads the same states.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_web import config
from verity_web.repo import get_repo

NOT_STARTED = "not started"
RUNNING = "running"
SEALED = "sealed"
INVALIDATED = "invalidated"
FAILED = "failed"

#: (number, title, stage_id), in canonical stage order.
STAGES: tuple[tuple[int, str, str], ...] = (
    (0, "Upload & ingest", "stage0"),
    (1, "Schema & profiling", "stage1"),
    (2, "Data health", "stage2"),
    (3, "Column roles", "stage3"),
    (4, "Rule synthesis (L0)", "stage4"),
    (5, "Contextual rule mining (L2)", "stage_l2"),
    (6, "Human review", "stage_human_review"),
    (7, "Rule execution", "stage_execute"),
    (8, "Export", "stage_export"),
)

STAGE_TITLES = {sid: title for _, title, sid in STAGES}


@dataclass
class StageState:
    """What the pipeline screen shows for one stage."""

    num: int
    title: str
    stage_id: str
    state: str = NOT_STARTED
    hash: str = ""
    created_at: str = ""
    #: Why the stage is in its state: the running sub-step, the error, or what invalidated it.
    reason: str = ""
    #: Live sub-step text while running, from bg_task's streaming log.
    log: list[str] = field(default_factory=list)
    active: bool = False
    display_state: str = ""
    elapsed: float = 0.0
    #: 0.0 to 1.0 when the stage reports "N of M"; None when it only names a phase.
    #: Never guessed — an unknown fraction renders as an indeterminate bar.
    fraction: float | None = None
    done: int = 0
    total: int = 0
    progress_text: str = ""
    subfraction: float | None = None
    subdone: int = 0
    subtotal: int = 0
    subtext: str = ""


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _version_of(path: Path, key: str = "pipeline_version") -> str | None:
    doc = _read_json(path, default=None)
    if not isinstance(doc, dict):
        return None
    return doc.get(key)


def _bg_state(run_dir: Path, stage_id: str) -> dict:
    from verity_web import bg_task

    try:
        return bg_task.get(run_dir, stage_id) or {}
    except Exception:
        return {}


#: "… 3 of 12 column pairs", "Reviewed 40/105 — R-…": the two shapes the stage
#: runners emit. Anything else leaves the fraction unknown.
_COUNT_RE = re.compile(r"(\d+)\s*(?:of|/)\s*(\d+)")


def _bg_progress(run_dir: Path, stage_id: str) -> tuple[str, float, list[str], tuple]:
    """``(sub_step, elapsed_seconds, tail, (done, total))`` for a running stage.

    ``bg_task`` stores only ``status``, so the named sub-step comes from the last
    line of its streaming log and the elapsed time from the status file's mtime.
    "Never a spinner without a name."
    """
    from verity_web import bg_task

    try:
        tail = bg_task.log_read(run_dir, stage_id, last_n=6) or []
    except Exception:
        tail = []
    started = run_dir / f".{stage_id}_bg.json"
    elapsed = 0.0
    if started.exists():
        import time

        elapsed = max(0.0, time.time() - started.stat().st_mtime)

    # Read the count off the most recent line that carries one, so a phase line
    # arriving after a counted line does not erase the progress already shown.
    counted = (0, 0)
    for line in reversed(tail):
        match = _COUNT_RE.search(line)
        if match:
            done, total = int(match.group(1)), int(match.group(2))
            if total > 0:
                counted = (min(done, total), total)
            break
    return (tail[-1] if tail else ""), elapsed, tail, counted


def _l2_live_progress(run_dir: Path) -> dict:
    return _read_json(run_dir / ".stage_l2_live.json", default={}) or {}


def _artefact_meta(run_id: str, stage_id: str, name: str) -> tuple[str, str]:
    """Return ``(short_hash, created_at)`` for a tracked artefact, or ``("", "")``."""
    try:
        record = get_repo().get(run_id, stage_id, name)
    except Exception:
        return "", ""
    if record is None:
        return "", ""
    created = getattr(record, "created_at", None)
    return record.sha256[:12], (created.isoformat(timespec="seconds") if created else "")


def _file_hash(path: Path) -> str:
    import hashlib

    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _stage_core(run_dir: Path, stage_id: str) -> tuple[str, str]:
    """Return ``(state, reason)`` from artefacts on disk, ignoring bg-task status.

    Most stages are ``sealed`` once their artefacts exist; stage 1 also needs its
    profiling pack sealed, and human review needs a sealed rule pack. A stage built by
    another pipeline version is ``invalidated``, with the current version named in the
    reason.
    """
    stale = (INVALIDATED, f"built by a different pipeline version (current {PIPELINE_VERSION})")

    if stage_id == "stage0":
        tables = run_dir / "00_tables"
        files = list(tables.glob("*.parquet")) if tables.exists() else []
        ok = (run_dir / "00_ingest_report.json").exists() and files
        return (SEALED, "") if ok else (NOT_STARTED, "")

    if stage_id == "stage1":
        pack_path = run_dir / "01_profiling_pack.json"
        pack = _read_json(pack_path, default=None)
        if not isinstance(pack, dict):
            return NOT_STARTED, ""
        if not (pack.get("pipeline_metadata") or {}).get("profiling_pack_sealed"):
            return NOT_STARTED, "profiling pack not sealed"
        return (SEALED, "") if pack.get("pipeline_version") == PIPELINE_VERSION else stale

    simple = {
        "stage2": "02_pre_existing_issues.json",
        "stage3": "03_column_role_manifest.json",
        "stage4": "04_rule_catalog_L0.json",
        "stage_execute": "08_violation_report.json",
    }
    if stage_id in simple:
        path = run_dir / simple[stage_id]
        if not path.exists():
            return NOT_STARTED, ""
        return (SEALED, "") if _version_of(path) == PIPELINE_VERSION else stale

    if stage_id == "stage_l2":
        if not (run_dir / "07_rule_catalog_L2.json").exists():
            return NOT_STARTED, ""
        meta = run_dir / "07_l2_meta.json"
        path = meta if meta.exists() else run_dir / "07_rule_catalog_L2.json"
        return (SEALED, "") if _version_of(path) == PIPELINE_VERSION else stale

    if stage_id == "stage_human_review":
        sealed = _read_json(run_dir / "07_l2_sealed_rule_pack.json", default=None)
        if isinstance(sealed, dict):
            return (SEALED, "") if sealed.get("sealed") else (RUNNING, "pack reopened for editing")
        if (run_dir / "07_l2_human_review.json").exists():
            return RUNNING, "review list built, nothing sealed yet"
        return NOT_STARTED, ""

    if stage_id == "stage_export":
        # Export leaves no artefact in the run directory, so look for an export bundle
        # beside it. Bundle folders are named for the first eight characters of the run id.
        exports = config.EXPORT_DIR
        hits = list(exports.glob(f"{run_dir.name[:8]}*")) if exports.exists() else []
        return (SEALED, "") if hits else (NOT_STARTED, "")

    return NOT_STARTED, ""


#: Which upstream stage invalidates which downstream ones, for the reason line.
_UPSTREAM = {
    "stage1": "stage0",
    "stage2": "stage1",
    "stage3": "stage1",
    "stage4": "stage3",
    "stage_l2": "stage4",
    "stage_human_review": "stage_l2",
    "stage_execute": "stage_human_review",
    "stage_export": "stage_execute",
}

_ARTEFACT_FOR_HASH = {
    "stage0": "00_ingest_report.json",
    "stage1": "01_profiling_pack.json",
    "stage2": "02_pre_existing_issues.json",
    "stage3": "03_column_role_manifest.json",
    "stage4": "04_rule_catalog_L0.json",
    "stage_l2": "07_rule_catalog_L2.json",
    "stage_human_review": "07_l2_sealed_rule_pack.json",
    "stage_execute": "08_violation_report.json",
}


def stage_states(run_id: str, *, with_logs: bool = False) -> list[StageState]:
    """Full stage strip for a run, newest bg-task status winning over disk state."""
    run_dir = config.RUNS_ROOT / run_id
    states: list[StageState] = []
    by_id: dict[str, StageState] = {}

    for num, title, stage_id in STAGES:
        st = StageState(num=num, title=title, stage_id=stage_id)
        core, reason = _stage_core(run_dir, stage_id)
        st.state, st.reason = core, reason
        st.display_state = core

        bg = _bg_state(run_dir, stage_id)
        status = bg.get("status")
        if status == "running":
            step, elapsed, tail, (done, total) = _bg_progress(run_dir, stage_id)
            st.state, st.reason, st.elapsed, st.active = RUNNING, step, elapsed, True
            st.display_state = RUNNING
            st.done, st.total = done, total
            st.fraction = (done / total) if total else None
            if with_logs:
                st.log = tail
            if stage_id == "stage_l2":
                live = _l2_live_progress(run_dir)
                live_fraction = live.get("step_fraction")
                if isinstance(live_fraction, (int, float)):
                    st.fraction = max(0.0, min(float(live_fraction), 1.0))
                st.progress_text = str(live.get("step_text") or "").strip()
                live_subfraction = live.get("detail_fraction")
                if isinstance(live_subfraction, (int, float)):
                    st.subfraction = max(0.0, min(float(live_subfraction), 1.0))
                st.subdone = int(live.get("detail_done") or 0)
                st.subtotal = int(live.get("detail_total") or 0)
                st.subtext = str(live.get("detail_text") or "").strip()
        elif status == "error" and core in (NOT_STARTED, RUNNING):
            st.state = FAILED
            st.display_state = FAILED
            err = str(bg.get("error") or "").strip()
            st.reason = err.splitlines()[-1] if err else ""

        if not st.active and stage_id == "stage_human_review" and st.state == RUNNING:
            if (run_dir / "07_l2_sealed_rule_pack.json").exists():
                st.display_state = "open for editing"
            elif (run_dir / "07_l2_human_review.json").exists():
                st.display_state = "ready for review"

        name = _ARTEFACT_FOR_HASH.get(stage_id)
        if name and st.state == SEALED:
            st.hash, st.created_at = _artefact_meta(run_id, stage_id, name)
            path = run_dir / name
            if not st.hash:
                st.hash = _file_hash(path)
            if not st.created_at and path.exists():
                # Fall back to the file's mtime, so an untracked artefact still shows a
                # creation time beside its hash.
                from datetime import datetime

                st.created_at = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")

        states.append(st)
        by_id[stage_id] = st

    # Name the upstream dependency on every invalidated stage, so the banner
    # never says "invalidated" without saying why.
    for st in states:
        if st.state != INVALIDATED:
            continue
        up = _UPSTREAM.get(st.stage_id)
        if up and by_id[up].state in (INVALIDATED, NOT_STARTED, FAILED):
            st.reason = f"upstream {STAGE_TITLES[up].lower()} is {by_id[up].state}"

    return states


def resume_summary(states: list[StageState]) -> str:
    """The banner headline: which stages were reused, which recomputed."""
    sealed = [s for s in states if s.state == SEALED]
    running = [s for s in states if s.state == RUNNING]
    bad = [s for s in states if s.state in (INVALIDATED, FAILED)]
    if not sealed and not running:
        return "no stages computed yet"
    parts = []
    if sealed:
        nums = [s.num for s in sealed]
        parts.append(f"stages {_ranges(nums)} reused")
    parts.append(f"{len(bad)} recomputed" if bad else "0 recomputed")
    if running:
        parts.append(f"{len(running)} running")
    return " · ".join(parts)


def _ranges(nums: list[int]) -> str:
    """Compress stage numbers into ranges: ``[0,1,2,4]`` gives ``0-2, 4``, written with an en dash."""
    if not nums:
        return "—"
    nums = sorted(set(nums))
    out, start, prev = [], nums[0], nums[0]
    for n in nums[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        out.append(str(start) if start == prev else f"{start}–{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(out)
