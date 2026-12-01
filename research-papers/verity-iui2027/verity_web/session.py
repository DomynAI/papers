# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Concept 1e — co-review: authoring a rule in conversation.

The assistant reports, the reviewer rules. You say what you want in language, the
assistant drafts an executable form, and you iterate. Every structured
consequence — the predicate, its diff, the violation preview, the approve gate —
materialises in the artefact pane beside the transcript, so the conversation never
becomes the record.

Two properties hold:

* **The transcript is the review log**, not a synthetic chat. Every turn
  corresponds to a recorded event, so it cannot say something the log does not.
* **Language never commits.** Talking produces a draft; only the artefact pane's
  approve gate — blocked until a preview has run on the current revision — puts a
  predicate in the pack. And if the assistant drafts something you dislike, the
  pane's fields and predicate are directly editable at any point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from verity_web import adapters, reviewlog

VERITY = "VERITY"
REVIEWER = "You"

#: Reading moves are collapsed into one turn per rule per run of them — a
#: transcript that lists forty "opened step 4" lines buries the decisions.
_READ_LABEL = {
    "open_step": "read step",
    "open_evidence": "opened the evidence",
    "open_node": "opened",
    "open_inspection": "opened the audit trace",
    "select": "looked at",
}


@dataclass
class Turn:
    """One turn of the co-review conversation."""

    who: str
    text: str
    meta: str = ""
    rule_id: str = ""
    #: Rendered as an aside rather than speech — a caution the turn carries.
    caution: str = ""
    facts: list[str] = field(default_factory=list)

    @property
    def is_assistant(self) -> bool:
        """Whether VERITY, not the reviewer, speaks this turn."""
        return self.who == VERITY


def _short(text: object, limit: int = 150) -> str:
    return " ".join(str(text or "").split())


def _stamp(event: dict) -> str:
    ts = str(event.get("ts") or "")
    return ts[:19].replace("T", " ")


def _step_name(index: int | str | None) -> str:
    try:
        i = int(index)  # pyright: ignore[reportArgumentType]  None raises TypeError, handled below
    except (TypeError, ValueError):
        return "a step"
    if 1 <= i <= 8:
        return f"step {i} ({adapters.STEP_LABELS[i - 1].lower()})"
    return f"step {index}"


#: Events that concern the whole run rather than one candidate.
_GLOBAL_ACTIONS = frozenset({"seal", "reopen"})


def build(run_id: str, workspace: adapters.Workspace, state: reviewlog.ReviewState, focus: str = "") -> list[Turn]:
    """The session so far, oldest first.

    With *focus* set, the transcript is scoped to that candidate plus run-level
    events — a conversation about one rule reads as a conversation, where an
    interleaving of forty rules does not.
    """
    note = adapters.handback_note(workspace)
    turns: list[Turn] = [
        Turn(who=VERITY, text=note["did"], meta="handback"),
        Turn(who=VERITY, text=note["unsettled"]),
        Turn(
            who=VERITY,
            text=note["not_asking"],
            caution=(
                "A predicate I drafted is provisional. Only a violation preview shows what it "
                "does, and only you can approve it."
            ),
        ),
    ]

    events = reviewlog.read_events(run_id)
    # A cleared transcript starts from the clear. The events before it are still in
    # the log and still reduce into state — this hides them, it does not undo them.
    if state.transcript_from:
        events = events[state.transcript_from :]
    if focus:
        events = [
            e for e in events if str(e.get("rule_id") or "") == focus or str(e.get("action") or "") in _GLOBAL_ACTIONS
        ]
    pending_reads: dict[str, list[str]] = {}

    def flush_reads() -> None:
        for rule_id, labels in pending_reads.items():
            if not labels:
                continue
            unique: list[str] = []
            for label in labels:
                if label not in unique:
                    unique.append(label)
            turns.append(
                Turn(
                    who=REVIEWER,
                    text=f"Read {', '.join(unique)} on {rule_id}.",
                    rule_id=rule_id,
                    meta="inspection",
                )
            )
        pending_reads.clear()

    for event in events:
        action = str(event.get("action") or "")
        rule_id = str(event.get("rule_id") or "")
        stamp = _stamp(event)

        if action in _READ_LABEL:
            if action == "select":
                continue  # selection is navigation, not a move worth a turn
            label = _READ_LABEL[action]
            if action == "open_step":
                label = f"{label} {_step_name(event.get('step'))}"
            elif action == "open_node":
                label = f"{label} the {str(event.get('kind') or 'evidence').replace('_', ' ')} source"
            pending_reads.setdefault(rule_id, []).append(label)
            continue

        flush_reads()
        candidate = workspace.get(rule_id)
        statement = _short(candidate.natural_language, 90) if candidate else rule_id

        if action == "keep":
            turns.append(Turn(REVIEWER, f"Keep {rule_id}.", stamp, rule_id, facts=[statement] if candidate else []))
        elif action == "reject":
            turns.append(Turn(REVIEWER, f"Reject {rule_id}.", stamp, rule_id, facts=[statement] if candidate else []))
        elif action == "unresolve":
            turns.append(Turn(REVIEWER, f"Take back my verdict on {rule_id}.", stamp, rule_id))
        elif action == "lane_move":
            turns.append(
                Turn(
                    REVIEWER,
                    f"Move {rule_id} to {adapters.LANE_LABEL.get(str(event.get('to')), str(event.get('to'))).lower()}.",
                    stamp,
                    rule_id,
                )
            )
        elif action == "draft":
            turns.append(Turn(REVIEWER, _short(event.get("request")), stamp, rule_id))
            predicate = _short(event.get("predicate"), 200)
            if event.get("parse_failed"):
                turns.append(
                    Turn(
                        VERITY,
                        _short(event.get("rationale")) or "I could not formalise that request.",
                        stamp,
                        rule_id,
                        caution="Your request and the previous rule are unchanged.",
                    )
                )
            else:
                turns.append(
                    Turn(
                        VERITY,
                        f"I drafted an executable form for {rule_id}.",
                        stamp,
                        rule_id,
                        facts=[predicate] if predicate else [],
                        caution=(
                            "I have not previewed it. It is provisional until you approve a preview of this revision."
                        ),
                    )
                )
        elif action == "edit_field":
            turns.append(
                Turn(
                    REVIEWER,
                    f"Revise the {event.get('field') or 'predicate'!s} on {rule_id}.",
                    stamp,
                    rule_id,
                    facts=[_short(event.get("to"), 200)],
                )
            )
            turns.append(
                Turn(
                    VERITY,
                    f"Recorded as revision {event.get('predicate_version')}. The previous preview no longer applies.",
                    stamp,
                    rule_id,
                )
            )
        elif action == "preview":
            flagged = int(event.get("n_flagged") or 0)
            rows = int(event.get("n_rows") or 0)
            status = str(event.get("status") or "")
            if status not in ("PASS", "FAIL"):
                turns.append(
                    Turn(
                        VERITY,
                        f"I could not execute {rule_id}: {_short(event.get('message'), 160)}",
                        stamp,
                        rule_id,
                        caution="Your request and the previous rule are unchanged.",
                    )
                )
            else:
                pct = (flagged / rows * 100.0) if rows else 0.0
                turns.append(
                    Turn(
                        VERITY,
                        f"I executed revision {event.get('predicate_version')} of {rule_id} against the "
                        f"snapshot: {flagged:,} of {rows:,} rows flagged ({pct:.2f}%).",
                        stamp,
                        rule_id,
                        caution=(
                            "Zero flagged rows shows only that this snapshot contains no violation."
                            if flagged == 0
                            else f"This flags {pct:.1f}% of the table, which may indicate a data problem "
                            "or an incorrect rule."
                            if pct > 20
                            else "A preview establishes what the predicate does here, not whether the rule is right."
                        ),
                    )
                )
        elif action == "approve_form":
            turns.append(
                Turn(
                    REVIEWER,
                    f"Approve the executable form of {rule_id} at revision {event.get('predicate_version')}.",
                    stamp,
                    rule_id,
                )
            )
        elif action == "discard_draft":
            turns.append(Turn(REVIEWER, f"Discard my draft of {rule_id}.", stamp, rule_id))
        elif action == "seal":
            turns.append(
                Turn(
                    REVIEWER,
                    f"Seal the pack: {event.get('n_rules')} rules, version {event.get('version')}.",
                    stamp,
                )
            )
            turns.append(
                Turn(
                    VERITY,
                    "Sealed. I have recorded your verdicts into cross-run memory, where they become "
                    "the defaults next time.",
                    stamp,
                    caution=("The seal records a decision made with these tools, not a proof of correctness."),
                )
            )
        elif action == "reopen":
            turns.append(Turn(REVIEWER, "Reopen the pack as a new version.", stamp))

    flush_reads()
    return turns


def reply_chips(candidate: adapters.Candidate | None, state: reviewlog.ReviewState) -> list[dict]:
    """The moves available beside the composer, each mapped to a real action.

    Language moves the work along; the artefact pane is what commits it — so every
    chip here posts to the same endpoint the buttons elsewhere post to.
    """
    if candidate is None:
        return []
    rule_id = candidate.rule_id
    chips = [
        {"label": "Show me the reasoning", "kind": "link", "view": "trace"},
        {"label": "Which sources bear on it?", "kind": "link", "view": "field"},
    ]
    if not state.sealed:
        if state.action_of(rule_id) != "keep":
            chips.append({"label": "Keep it", "kind": "verdict", "action": "keep"})
        if state.action_of(rule_id) != "reject":
            chips.append({"label": "Reject it", "kind": "verdict", "action": "reject"})
    return chips


#: Openers offered when the reviewer has not said anything yet about a candidate.
def prompt_suggestions(candidate: adapters.Candidate | None) -> list[str]:
    """Concrete things to ask, drawn from what is actually contested.

    Suggestions, never auto-submitted: the request that goes to the assistant is
    always one the reviewer typed or explicitly clicked.
    """
    if candidate is None:
        return ["Describe a rule this table should enforce"]
    out: list[str] = []
    if "threshold" in candidate.contested or candidate.form.threshold:
        out.append("Tighten the bound")
    if "direction" in candidate.contested:
        out.append("The direction is reversed — swap it")
    if candidate.form.scope == "every row":
        out.append("This should only apply when the value is present")
    out.append("Explain what this would flag in practice")
    return out[:3]
