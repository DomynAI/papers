# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""The review record: an append-only log, and the state reduced from it.

``review_log.jsonl`` beside the run's artefacts is the source of truth. Session
state is a cache of the log, never the other way round — that is what makes
resumability real rather than a session-scoped illusion: kill the server
mid-review, restart, and every verdict, draft, and approval is still there.

Reading is logged but never reduced. Opening evidence, a trace step, or a graph
node appends an event, because which steps a reviewer opens before acting is a
behavioural measure the evaluation depends on; it must not change a rule's state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from verity_web import config

LOG_NAME = "review_log.jsonl"
SEALS_DIR = "review_seals"

#: Actions that change a candidate's state.
VERDICTS = ("keep", "reject", "modify", "unresolve")
#: Actions recorded for measurement only. The reducer ignores them.
READ_ACTIONS = ("select", "open_evidence", "open_step", "open_node", "open_inspection")

#: What a candidate's tag reads, keyed by review status. The first three keys are
#: verdicts, so `action_of` doubles as the status for anything already decided.
STATUS_LABEL = {
    "keep": "Accepted",
    "modify": "Modified",
    "reject": "Rejected",
    "visited": "Not accepted",
    "unvisited": "Not visited",
}

# Rule states, in the order the authoring loop moves through them.
DRAFT = "draft"
FORMALIZATION_PENDING = "formalization pending"
PREVIEW_AVAILABLE = "preview available"
REVIEWER_APPROVED = "reviewer approved"
BLOCKED = "blocked"


def log_path(run_id: str) -> Path:
    """Path of the run's append-only review log."""
    return config.RUNS_ROOT / run_id / LOG_NAME


def seals_dir(run_id: str) -> Path:
    """Folder that holds the run's sealed pack versions."""
    return config.RUNS_ROOT / run_id / SEALS_DIR


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def append(run_id: str, action: str, **fields: object) -> dict:
    """Append one event. Every lane move, edit, preview, and verdict lands here."""
    event: dict[str, object] = {"ts": _now(), "actor": config.ACTOR, "action": action}
    event.update({k: v for k, v in fields.items() if v is not None})
    path = log_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    return event


def read_events(run_id: str) -> list[dict]:
    """Every event in the run's review log, oldest first; unreadable lines are skipped."""
    path = log_path(run_id)
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except Exception:
            continue  # a torn final line must not lose the rest of the history
    return events


def predicate_hash(text: str) -> str:
    """Short content hash that identifies a predicate version."""
    return hashlib.sha256(str(text or "").encode()).hexdigest()[:12]


@dataclass
class Draft:
    """A reviewer's in-progress edit of one candidate.

    The predicate is the whole executable state: the five structured fields are
    always derived from it, so there is no second place for them to disagree.
    """

    request: str = ""
    natural_language: str = ""
    predicate: str = ""
    version: int = 1
    rationale: str = ""
    added: bool = False
    columns: list[str] = field(default_factory=list)
    table: str = ""


@dataclass
class Preview:
    """A violation preview, valid only for the predicate version it ran against."""

    version: int
    status: str
    n_flagged: int
    n_rows: int
    rows: list[dict] = field(default_factory=list)
    buckets: list[int] = field(default_factory=list)
    message: str = ""
    executed_at: str = ""
    snapshot: str = ""
    predicate_hash: str = ""
    rendered_sql: str = ""

    @property
    def pct(self) -> float:
        """Share of checked rows the preview flagged, in percent."""
        return (self.n_flagged / self.n_rows * 100.0) if self.n_rows else 0.0

    @property
    def failed(self) -> bool:
        """Whether the engine produced no pass or fail verdict."""
        return self.status not in ("PASS", "FAIL", "ok")


@dataclass
class ReviewState:
    """Everything the log says about a run, as of now."""

    actions: dict[str, str] = field(default_factory=dict)
    lane_overrides: dict[str, str] = field(default_factory=dict)
    drafts: dict[str, Draft] = field(default_factory=dict)
    previews: dict[str, Preview] = field(default_factory=dict)
    approved: dict[str, int] = field(default_factory=dict)
    #: rule_ids approved without an executable preview behind them.
    unverified: set[str] = field(default_factory=set)
    rationales: dict[str, str] = field(default_factory=dict)
    additions: list[str] = field(default_factory=list)
    #: rule_id -> [(step_index, ts)], the RQ2 behavioural measure.
    opened_steps: dict[str, list] = field(default_factory=dict)
    opened_evidence: dict[str, int] = field(default_factory=dict)
    #: rule_ids the reviewer has put on screen at least once. Reading still does
    #: not change a rule's state; this only separates "undecided and unseen" from
    #: "undecided but already looked at" in the list.
    visited: set[str] = field(default_factory=set)
    #: The last candidate the reviewer touched, read or write. Leaving a screen and
    #: coming back should land where the reviewer left off, not at the top.
    last_rule: str = ""
    #: Index into the event stream where the reviewer last cleared the transcript.
    #: Clearing hides history; it never deletes it, because the log is the record.
    transcript_from: int = 0
    sealed: bool = False
    seal_version: int = 0
    n_events: int = 0

    def action_of(self, rule_id: str) -> str:
        """The reviewer's latest action on ``rule_id``, or an empty string."""
        return self.actions.get(rule_id, "")

    def resolved(self, rule_id: str) -> bool:
        """Whether the reviewer kept, rejected or modified ``rule_id``."""
        return self.action_of(rule_id) in ("keep", "reject", "modify")

    def status_of(self, rule_id: str) -> str:
        """The review status slug behind the tag on a candidate row."""
        action = self.action_of(rule_id)
        if action in STATUS_LABEL:
            return action
        return "visited" if rule_id in self.visited else "unvisited"

    def status_label(self, rule_id: str) -> str:
        """The text of the status tag on a candidate row."""
        return STATUS_LABEL[self.status_of(rule_id)]

    def draft_of(self, rule_id: str) -> Draft | None:
        """The current authoring draft of ``rule_id``, if any."""
        return self.drafts.get(rule_id)

    def preview_of(self, rule_id: str) -> Preview | None:
        """The latest preview of ``rule_id``, if any."""
        return self.previews.get(rule_id)

    def version_of(self, rule_id: str) -> int:
        """The draft version of ``rule_id``; 0 when it has no draft."""
        draft = self.drafts.get(rule_id)
        return draft.version if draft else 0

    def preview_is_current(self, rule_id: str) -> bool:
        """A predicate cannot enter the pack without a preview of its current version."""
        preview = self.previews.get(rule_id)
        if preview is None or preview.failed:
            return False
        return preview.version == self.version_of(rule_id)

    def preview_unexecutable(self, rule_id: str) -> bool:
        """A preview ran on this version and the engine could not produce a verdict.

        Not every true rule is checkable against one snapshot — a reference to a
        table this run does not carry, for instance. Such a rule is unverified, not
        wrong, so it must not be trapped behind a gate it can never pass.
        """
        preview = self.previews.get(rule_id)
        if preview is None or preview.version != self.version_of(rule_id):
            return False
        return preview.failed

    def can_approve(self, rule_id: str) -> bool:
        """Approval needs an executed preview, or a preview that proved it cannot run."""
        return self.preview_is_current(rule_id) or self.preview_unexecutable(rule_id)

    def is_approved(self, rule_id: str) -> bool:
        """Whether the current version of ``rule_id`` is approved."""
        return self.approved.get(rule_id, -1) == self.version_of(rule_id)

    def approved_without_evidence(self, rule_id: str) -> bool:
        """Approved on a predicate the engine could not run. The seal must say so."""
        return self.is_approved(rule_id) and rule_id in self.unverified

    def rule_state(self, rule_id: str) -> str:
        """The badge shown in the authoring pane header."""
        draft = self.drafts.get(rule_id)
        if draft is None:
            return DRAFT
        if self.is_approved(rule_id):
            return REVIEWER_APPROVED
        preview = self.previews.get(rule_id)
        if preview is not None and preview.failed and preview.version == draft.version:
            return BLOCKED
        if self.preview_is_current(rule_id):
            return PREVIEW_AVAILABLE
        return FORMALIZATION_PENDING


def _preview_from_event(event: dict) -> Preview:
    return Preview(
        version=int(event.get("predicate_version") or 0),
        status=str(event.get("status") or ""),
        n_flagged=int(event.get("n_flagged") or 0),
        n_rows=int(event.get("n_rows") or 0),
        rows=list(event.get("rows") or []),
        buckets=list(event.get("buckets") or []),
        message=str(event.get("message") or ""),
        executed_at=str(event.get("ts") or ""),
        snapshot=str(event.get("snapshot") or ""),
        predicate_hash=str(event.get("predicate_hash") or ""),
        rendered_sql=str(event.get("rendered_sql") or ""),
    )


def reduce_state(run_id: str) -> ReviewState:
    """Replay the log into the current state. Read events are counted, not applied."""
    state = ReviewState()
    for event in read_events(run_id):
        action = str(event.get("action") or "")
        rule_id = str(event.get("rule_id") or "")
        state.n_events += 1
        if rule_id:
            state.last_rule = rule_id

        if action in READ_ACTIONS:
            if rule_id:
                state.visited.add(rule_id)
            if action == "open_step" and rule_id:
                state.opened_steps.setdefault(rule_id, []).append((int(event.get("step") or 0), event.get("ts")))
            elif action in ("open_evidence", "open_node", "open_inspection") and rule_id:
                state.opened_evidence[rule_id] = state.opened_evidence.get(rule_id, 0) + 1
            continue

        if action in VERDICTS and rule_id:
            if action == "unresolve":
                state.actions.pop(rule_id, None)
            else:
                state.actions[rule_id] = action
            if event.get("rationale"):
                state.rationales[rule_id] = str(event["rationale"])

        elif action == "lane_move" and rule_id:
            state.lane_overrides[rule_id] = str(event.get("to") or "")

        elif action == "draft" and rule_id:
            draft = Draft(
                request=str(event.get("request") or ""),
                natural_language=str(event.get("natural_language") or ""),
                predicate=str(event.get("predicate") or ""),
                version=int(event.get("predicate_version") or 1),
                rationale=str(event.get("rationale") or ""),
                added=bool(event.get("added")),
                columns=list(event.get("columns") or []),
                table=str(event.get("table") or ""),
            )
            state.drafts[rule_id] = draft
            if draft.added and rule_id not in state.additions:
                state.additions.append(rule_id)
            # A new draft invalidates any prior preview and approval.
            state.previews.pop(rule_id, None)
            state.approved.pop(rule_id, None)
            state.unverified.discard(rule_id)

        elif action == "edit_field" and rule_id:
            draft = state.drafts.get(rule_id)
            if draft is None:
                continue
            key, value = str(event.get("field") or ""), event.get("to")
            if key == "predicate":
                draft.predicate = str(value or "")
            elif key == "natural_language":
                draft.natural_language = str(value or "")
            # A direct edit invalidates the preview: the state returns to
            # formalization pending and approval must be earned again.
            draft.version = int(event.get("predicate_version") or draft.version + 1)
            state.previews.pop(rule_id, None)
            state.approved.pop(rule_id, None)
            state.unverified.discard(rule_id)

        elif action == "preview" and rule_id:
            state.previews[rule_id] = _preview_from_event(event)

        elif action == "approve_form" and rule_id:
            state.approved[rule_id] = int(event.get("predicate_version") or 0)
            if event.get("unverified"):
                state.unverified.add(rule_id)
            else:
                state.unverified.discard(rule_id)

        elif action == "discard_draft" and rule_id:
            state.drafts.pop(rule_id, None)
            state.previews.pop(rule_id, None)
            state.approved.pop(rule_id, None)
            state.unverified.discard(rule_id)
            # An addition is nothing but its draft. Leaving it in `additions` after
            # the draft is gone leaves a rule that cannot be opened, approved, or
            # discarded again — and it blocks the seal for good.
            if rule_id in state.additions:
                state.additions.remove(rule_id)
            if state.actions.get(rule_id) == "modify":
                state.actions.pop(rule_id, None)
            if rule_id in state.additions:
                state.additions.remove(rule_id)

        elif action == "seal":
            state.sealed = True
            state.seal_version = int(event.get("version") or state.seal_version + 1)

        elif action == "reopen":
            state.sealed = False

        elif action == "reset_review":
            # Start the review again from the mined lanes. Every decision, draft,
            # preview, and approval is dropped from *state* — the events stay in the
            # log, so the reset itself is auditable and nothing is rewritten.
            state.actions.clear()
            state.lane_overrides.clear()
            state.drafts.clear()
            state.previews.clear()
            state.approved.clear()
            state.unverified.clear()
            state.rationales.clear()
            state.additions.clear()
            state.visited.clear()
            state.opened_steps.clear()
            state.opened_evidence.clear()
            state.last_rule = ""
            state.sealed = False
            state.transcript_from = state.n_events

        elif action == "clear_session":
            # Everything before this point stays in the log and still counts; the
            # transcript simply starts reading from here.
            state.transcript_from = state.n_events

    return state


def seal_versions(run_id: str) -> list[dict]:
    """Every seal this workspace has recorded, newest first."""
    directory = seals_dir(run_id)
    if not directory.exists():
        return []
    out = []
    for path in sorted(directory.glob("*_seal.json")):
        try:
            out.append(json.loads(path.read_text()))
        except Exception:
            continue
    out.sort(key=lambda d: int(d.get("version") or 0), reverse=True)
    return out


def write_seal(run_id: str, doc: dict) -> int:
    """Persist a numbered seal beside the run and return its version."""
    directory = seals_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    version = len(list(directory.glob("*_seal.json"))) + 1
    doc = {**doc, "version": version}
    (directory / f"{version:03d}_seal.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False, default=str))
    return version


def diff_versions(older: dict, newer: dict) -> dict:
    """Rule-level diff between two seals.

    Two rules with identical natural language but a different operator,
    threshold, direction, or negation are **distinct** — identity is the
    executable form, never the prose.
    """

    def index(doc: dict) -> dict[str, dict]:
        return {str(r.get("rule_id")): r for r in (doc.get("rules") or [])}

    old, new = index(older), index(newer)
    added = [new[k] for k in new if k not in old]
    removed = [old[k] for k in old if k not in new]
    changed = []
    for key in sorted(set(old) & set(new)):
        a, b = old[key], new[key]
        if a.get("predicate_hash") != b.get("predicate_hash") or a.get("structured") != b.get("structured"):
            changed.append({"rule_id": key, "from": a, "to": b})
    return {"added": added, "removed": removed, "changed": changed}
