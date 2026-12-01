# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Pipeline artefacts → the interface's data contract.

One adapter module, so renaming happens here and never in a view. Three fields
the pipeline does not store are derived here, and each one carries an honesty
constraint:

* ``lane_reasons`` is **required**. A silent lane assignment is the failure mode
  the paper argues against, so a candidate with no reason renders the literal
  "no routing reason recorded" rather than an empty space.
* ``stability`` is a **count of drafts**, never a percentage, bar, gauge, or the
  word "confidence". The review entry stores per-step agreement as floats; the
  real counts are recovered from the Tab-CoT record, one entry per draft.
* ``EvidenceRef.caution`` is **required**: what this evidence cannot establish.

Sources, per run directory:
  07_l2_human_review.json    the reviewed candidate list (lanes, validity, agreement)
  07_l2_context_bundles.json profiles, mined signal + support, sampled rows
  07_l2_tab_cot/<ref>.json   one key per self-consistency draft, with its 8 steps
  l2_review_memory.json      cross-run verdicts on equivalent signatures
  07_l2_meta.json            inferred domain, human notes
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from verity_builder.level2 import memory as l2memory
from verity_builder.level2 import taxonomy
from verity_web import config, structured
from verity_web.repo import read_json

# Single source of truth for the routing threshold — imported rather than copied
# so the lane policy sentence cannot drift from the policy that produced the lane.
LOW_AGREEMENT = taxonomy._LOW_AGREEMENT_THRESHOLD

LANES = ("CONFIRMED", "NEEDS_JUDGMENT", "SUPPRESSED")

LANE_LABEL = {
    "CONFIRMED": "Higher support",
    "NEEDS_JUDGMENT": "Needs judgment",
    "SUPPRESSED": "Deferred",
    # Not a lane of mined candidates: work the reviewer started. It is listed with
    # the lanes because a rule with no lane is a rule with nowhere to be found.
    "DRAFTS": "Drafts",
}

#: Lanes are defaults, never verdicts — this sentence says so on every lane.
LANE_POLICY = {
    "CONFIRMED": (
        "Candidates the drafts agreed on, judged valid in this domain, and that fire "
        "normally against this snapshot. Batched for a glance rather than a reading. "
        "Lane assignment is a default, never a verdict."
    ),
    "NEEDS_JUDGMENT": (
        "Candidates where signals conflict, direction is contestable, or the rule encodes "
        "intent the data cannot settle. Lane assignment is a default, never a verdict."
    ),
    "SUPPRESSED": (
        "Candidates that restate another rule, hold only because a column is constant here, "
        "or carry no executable predicate. Nothing is deleted: every one stays inspectable "
        "and promotable. Lane assignment is a default, never a verdict."
    ),
    "DRAFTS": (
        "Rules you added and mined rules you are part-way through changing. A draft "
        "enters the pack only once its executable form is approved; until then it "
        "stands between you and a seal, so it is listed here rather than nowhere."
    ),
}

#: The eight Tab-CoT sub-questions, short enough to fit the rail. Fixed labels;
#: the full sub-question text is kept as the step-detail heading.
STEP_LABELS = (
    "Domain",
    "Vacuity",
    "Direction",
    "Semantics",
    "Formalization",
    "Cross-check",
    "Exceptions",
    "Verdict",
)

#: The step whose agreement describes the canonical predicate — what the tick row
#: on a candidate row reports, since the executable form sits beside it.
PREDICATE_STEP = 5

EVIDENCE_ORDER = ("profile", "dependency", "examples", "drafts", "prior_run", "documentation")

EVIDENCE_TITLE = {
    "profile": "Column profile",
    "dependency": "Mined dependency",
    "examples": "Sampled rows",
    "drafts": "Model drafts",
    "prior_run": "Prior run",
    "documentation": "Documentation",
}

STANCE_TEXT = {
    "supports": "supports this candidate",
    "supports_weakly": "weakly supports this candidate",
    "objects": "objects to this candidate",
    "stale": "evidence stale — candidate unresolved",
}


@dataclass
class Stability:
    """Draft agreement as counts. Never rendered as a percentage."""

    n_drafts: int = 0
    n_agree: int = 0
    #: step index -> (n_agree, n_drafts)
    per_step: dict[int, tuple[int, int]] = field(default_factory=dict)
    n_unparsed: int = 0

    @property
    def label(self) -> str:
        """How many drafts agree, as shown in the margin."""
        if not self.n_drafts:
            return "no drafts recorded"
        return f"{self.n_agree} of {self.n_drafts} drafts agree"

    def ticks(self) -> list[bool]:
        """One square per draft: filled = agreed, hollow = dissented."""
        return [i < self.n_agree for i in range(self.n_drafts)]

    def step_ticks(self, index: int) -> list[bool]:
        """One square per draft at audit step ``index``: filled = agreed."""
        agree, total = self.per_step.get(index, (0, self.n_drafts))
        return [i < agree for i in range(total)]

    def step_label(self, index: int) -> str:
        """How many drafts agree at audit step ``index``."""
        agree, total = self.per_step.get(index, (0, self.n_drafts))
        return f"{agree} of {total} drafts agree" if total else "no drafts recorded"

    def is_split(self, index: int) -> bool:
        """Did fewer than all drafts agree at this step? This is what the rail shows."""
        agree, total = self.per_step.get(index, (0, 0))
        return bool(total) and agree < total


@dataclass
class Draft:
    """One audit draft's position at a step, and whether it dissented from the majority."""

    n: int
    position: str
    dissented: bool


@dataclass
class AuditStep:
    """One step of the audit protocol, with the position of every draft."""

    index: int
    label: str
    sub_question: str
    process: str
    evidence_summary: str
    drafts: list[Draft] = field(default_factory=list)


@dataclass
class Fact:
    """One key-value fact in an evidence card; ``adverse`` marks facts that argue against the rule."""

    key: str
    value: str
    adverse: bool = False


@dataclass
class EvidenceRef:
    """One piece of evidence for a candidate, with what it cannot establish."""

    kind: str
    stance: str
    title: str
    body: str
    #: What this evidence cannot establish. Required — never empty.
    caution: str
    facts: list[Fact] = field(default_factory=list)
    artefact: str = ""

    @property
    def stance_text(self) -> str:
        """The stance as the reviewer reads it."""
        return STANCE_TEXT.get(self.stance, self.stance)


@dataclass
class Candidate:
    """One candidate rule as the workspace shows it: statement, predicate, lane, evidence and audit."""

    rule_id: str
    natural_language: str
    family: str
    display_family: str
    columns: list[str]
    predicate: str
    lane: str
    lane_reasons: list[str]
    mark: str
    stability: Stability
    form: structured.StructuredForm
    contested: set[str]
    source: str
    severity: str
    interestingness: float
    table: str
    evidence: list[EvidenceRef] = field(default_factory=list)
    audit: list[AuditStep] = field(default_factory=list)
    prior_run: dict | None = None
    reasoning_ref: str = ""
    bundle_id: str = ""
    original_predicate: str = ""
    original_nl: str = ""
    corrected: bool = False
    #: The full review entry, for the seal manifest and re-derivation.
    raw: dict = field(default_factory=dict)

    @property
    def relational(self) -> bool:
        """Whether the rule relates several columns or tables."""
        return str(self.family).upper() in structured.RELATIONAL_FAMILIES

    @property
    def short_nl(self) -> str:
        """The statement with its whitespace collapsed."""
        return " ".join(self.natural_language.split())

    def evidence_by_kind(self, kind: str) -> EvidenceRef | None:
        """The first evidence card of ``kind``, if any."""
        return next((e for e in self.evidence if e.kind == kind), None)


@dataclass
class Workspace:
    """Everything the review screens show for one run."""

    run_id: str
    table_id: str
    table_name: str
    rows: int
    domain: str
    candidates: list[Candidate]
    by_lane: dict[str, list[Candidate]]
    generated_by: str
    human_notes: str = ""

    @property
    def counts(self) -> dict[str, int]:
        """Number of candidates in each lane."""
        return {lane: len(self.by_lane.get(lane, [])) for lane in LANES}

    def get(self, rule_id: str) -> Candidate | None:
        """The candidate with ``rule_id``, if any."""
        return next((c for c in self.candidates if c.rule_id == rule_id), None)

    def lane_of(self, rule_id: str) -> str:
        """The lane of ``rule_id``; unknown ids count as Needs judgment."""
        candidate = self.get(rule_id)
        return candidate.lane if candidate else "NEEDS_JUDGMENT"


def _conclusion_key(conclusion: object) -> str:
    return json.dumps(conclusion or {}, sort_keys=True, default=str)


def _conclusion_text(conclusion: object) -> str:
    """A draft's position at a step, in as few words as carry the meaning."""
    if not isinstance(conclusion, dict) or not conclusion:
        return "(no conclusion recorded)"
    parts = []
    for key in sorted(conclusion):
        value = conclusion[key]
        if isinstance(value, (dict, list)):
            value = json.dumps(value, default=str)
        text = " ".join(str(value).split())
        parts.append(f"{key.replace('_', ' ')}: {text}")
    return "; ".join(parts)


def _rows_by_step(parsed: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for row in parsed.get("rows") or []:
        try:
            step = int(row.get("step") or 0)
        except (TypeError, ValueError):
            continue
        if 1 <= step <= 8:
            out[step] = row
    return out


def load_drafts(run_dir: Path, reasoning_ref: str) -> tuple[list[dict], int]:
    """``(parsed_drafts, n_unparsed)`` for one candidate, in draft order."""
    if not reasoning_ref:
        return [], 0
    record = read_json(run_dir / reasoning_ref, default={}) or {}
    if not isinstance(record, dict):
        return [], 0
    drafts, unparsed = [], 0
    for key in sorted(record, key=lambda k: int(k) if str(k).isdigit() else 0):
        parsed = dict((record.get(key) or {}).get("parsed") or {})
        if parsed.get("parsing_failure") or not parsed.get("rows"):
            unparsed += 1
            continue
        parsed["draft_n"] = (int(key) if str(key).isdigit() else 0) + 1
        drafts.append(parsed)
    return drafts, unparsed


def stability_of(drafts: list[dict], n_unparsed: int = 0) -> Stability:
    """Count, per step, how many drafts reached the modal conclusion.

    Keep the result a count rather than a ratio, so the interface can show only
    "{n_agree} of {n_drafts} drafts agree" and the tick row.
    """
    total = len(drafts)
    stability = Stability(n_drafts=total, n_agree=total, n_unparsed=n_unparsed)
    if not total:
        return stability

    by_draft = [_rows_by_step(d) for d in drafts]
    for step in range(1, 9):
        keys = [_conclusion_key(rows[step].get("conclusion")) for rows in by_draft if step in rows]
        if not keys:
            continue
        modal, n_agree = Counter(keys).most_common(1)[0]
        stability.per_step[step] = (n_agree, len(keys))

    agree, n = stability.per_step.get(PREDICATE_STEP, (total, total))
    stability.n_agree, stability.n_drafts = agree, n or total
    return stability


def _step_evidence(index: int, bundle: dict, entry: dict, drafts: list[dict]) -> str:
    """The symbolic facts a step actually had in front of it.

    Read from the context bundle the step was given, not from the conclusion the
    draft reached — otherwise the "evidence consulted" well just restates the
    answer, which is exactly the circularity the inspection surface should avoid.
    """
    signal = bundle.get("signal") or {}
    support = signal.get("support") or {}
    ref = signal.get("l1_ref") or {}
    profiles = {**(bundle.get("lhs_profiles") or {}), **(bundle.get("rhs_profiles") or {})}
    fingerprint = bundle.get("dataset_fingerprint") or {}
    samples = bundle.get("row_samples") or []
    lines: list[str] = []

    if index == 1:
        if fingerprint:
            lines.append(f"domain_tag = {fingerprint.get('domain_tag')!r}")
            lines.append(f"fingerprint_confidence = {_fmt(fingerprint.get('confidence'))}")
            distribution = fingerprint.get("semantic_type_distribution") or {}
            for key in sorted(distribution):
                lines.append(f"semantic_type[{key}] = {_fmt(distribution[key])}")
    elif index == 2:
        for column in sorted(profiles):
            prof = profiles[column] or {}
            lines.append(
                f"{column}: distinct_count = {_fmt(prof.get('distinct_count'))}, "
                f"null_rate = {_fmt(prof.get('null_rate'))}"
            )
        lines.append(f"symbolic vacuity pre-check = {signal.get('trivial_reason') or 'fires_normally'}")
    elif index == 3:
        if signal:
            lines.append(f"{' + '.join(signal.get('lhs') or []) or '∅'} → {signal.get('rhs') or '∅'}")
            lines.append(f"support_rate = {_fmt(support.get('support_rate'))}")
            lines.append(f"{support.get('metric')} = {_fmt(support.get('metric_value'))}")
            if ref:
                lines.append(f"algorithm = {ref.get('algorithm')}")
                lines.append(
                    f"n_groups = {_fmt(ref.get('n_groups'))}, "
                    f"conflicting_groups = {_fmt(ref.get('conflicting_groups'))}"
                )
    elif index == 4:
        tiers = Counter(str(s.get("tier") or "?") for s in samples)
        for tier, count in sorted(tiers.items()):
            lines.append(f"{tier}_rows_supplied = {count}")
        for sample in samples[:2]:
            if sample.get("note"):
                lines.append(f"note: {sample['note']}")
    elif index == 5:
        lines.append(
            f"mined predicate = {entry.get('original_formal_predicate') or entry.get('formal_predicate') or '∅'}"
        )
        proposed = sorted({str(d.get("formal_predicate") or "") for d in drafts if d.get("formal_predicate")})
        for i, text in enumerate(proposed, start=1):
            lines.append(f"draft predicate {i} = {text}")
    elif index == 6:
        for rule in (bundle.get("l0_rules_for_columns") or [])[:6]:
            lines.append(f"{rule.get('rule_id')}: {rule.get('formal_predicate')}")
    elif index == 7:
        for column in sorted(profiles):
            lines.append(f"{column}: null_rate = {_fmt((profiles[column] or {}).get('null_rate'))}")
        edge = [s for s in samples if str(s.get("tier")) in ("boundary", "residual")]
        lines.append(f"boundary_or_residual_rows_supplied = {len(edge)}")
    elif index == 8:
        lines.append(f"self-consistency confidence = {_fmt(entry.get('confidence_score'))}")
        lines.append(f"interestingness = {_fmt(entry.get('interestingness_score'))}")
        lines.append(
            f"consensus validity = {entry.get('validity')}, utility = {entry.get('utility')}, "
            f"vacuity = {entry.get('vacuity')}"
        )

    if not lines:
        return "no symbolic evidence was recorded for this step"
    return "\n".join(lines)


def audit_of(
    drafts: list[dict], stability: Stability, bundle: dict | None = None, entry: dict | None = None
) -> list[AuditStep]:
    """The eight stations, from the drafts' own recorded reasoning."""
    if not drafts:
        return []
    bundle = bundle or {}
    entry = entry or {}
    by_draft = [_rows_by_step(d) for d in drafts]
    representative = by_draft[0]
    steps: list[AuditStep] = []

    for index in range(1, 9):
        rows = [(d, rows_by_step) for d, rows_by_step in zip(drafts, by_draft) if index in rows_by_step]
        if not rows and index not in representative:
            continue
        base = representative.get(index) or (rows[0][1][index] if rows else {})
        keys = [_conclusion_key(r[index].get("conclusion")) for _, r in rows]
        modal = Counter(keys).most_common(1)[0][0] if keys else ""

        cards = []
        for draft, rows_by_step in rows:
            row = rows_by_step[index]
            key = _conclusion_key(row.get("conclusion"))
            cards.append(
                Draft(
                    n=int(draft.get("draft_n") or 0),
                    position=_conclusion_text(row.get("conclusion")),
                    dissented=bool(keys) and key != modal,
                )
            )

        steps.append(
            AuditStep(
                index=index,
                label=STEP_LABELS[index - 1],
                sub_question=str(base.get("sub_question") or f"Step {index}"),
                process=str(base.get("process") or ""),
                evidence_summary=_step_evidence(index, bundle, entry, drafts),
                drafts=cards,
            )
        )
    return steps


def _clip(text: str, limit: int = 72) -> str:
    """Keep a reason sentence readable when a draft's position is a SQL blob."""
    return " ".join(str(text or "").split())


def lane_reasons_of(entry: dict, prior: dict | None) -> tuple[list[str], str]:
    """``(reasons, short_mark)``.

    Mirrors the branch order of ``taxonomy.derive_lane`` so the sentences describe
    the policy that actually produced the lane, and does not invent a reason when
    none applies.
    """
    reasons: list[str] = []
    mark = ""

    hint = str(entry.get("lane_hint") or "")
    duplicate = entry.get("duplicate_of")
    subsumed = entry.get("subsumed_by")
    validity = str(entry.get("validity") or "")
    vacuity = str(entry.get("vacuity") or "")
    utility = str(entry.get("utility") or "")
    rule_type = str(entry.get("rule_type") or "")
    corrected = bool(entry.get("corrected"))
    agreement = float(entry.get("agreement_overall") or 1.0)
    axis = entry.get("disagreement_axis") or {}

    # Suppression branches
    if hint == "documentation":
        reasons.append("Documentation only: this candidate has no executable predicate by design.")
        mark = "documentation, not executable"
    elif hint == "empty_predicate":
        reasons.append("No executable predicate was produced for this candidate.")
        mark = "no executable predicate"
    elif hint == "review_parse_failed":
        reasons.append("The assistant's structured review could not be parsed, so nothing was judged.")
        mark = "review unparsed"

    if duplicate:
        reasons.append(f"Restates candidate {duplicate} with the same predicate over the same columns.")
        mark = mark or f"duplicate of {duplicate}"
    elif subsumed:
        reasons.append(f"Subsumed by candidate {subsumed}, which covers the same columns with more support.")
        mark = mark or f"subsumed by {subsumed}"

    if validity == "invalid":
        reasons.append("The drafts judged this invalid as a real-world rule in this domain.")
        mark = mark or "judged invalid"
    if vacuity == "vacuous_in_snapshot":
        reasons.append("Holds only because a column is constant in this snapshot, so it may never fire.")
        mark = mark or "vacuous in this snapshot"
    elif vacuity == "tautological":
        reasons.append("The predicate is a tautology: it cannot be violated.")
        mark = mark or "tautological"

    if prior and prior.get("last_verdict") == "rejected":
        when = prior.get("rejected_on") or "a prior run"
        reasons.append(f"You rejected an equivalent rule on {when}; carried over from cross-run memory.")
        mark = mark or "rejected in a prior run"

    # Needs-judgment branches
    if rule_type == "CONJECTURED":
        reasons.append("Conjectured by the assistant rather than mined from a symbolic signal.")
        mark = mark or "conjectured, no mined signal"
    if validity == "uncertain":
        reasons.append("The drafts did not settle whether this is a real rule in this domain.")
        mark = mark or "validity unsettled"
    if utility == "none":
        reasons.append("Judged unable to flag a real defect even if it were violated.")
        mark = mark or "may never flag a defect"
    if corrected:
        reasons.append("The assistant rewrote the mined rule, so the statement you see is not what was mined.")
        mark = mark or "predicate rewritten by the assistant"
    if agreement < LOW_AGREEMENT:
        step = axis.get("step")
        modal_a, modal_b = str(axis.get("modal_a") or ""), str(axis.get("modal_b") or "")
        if step and modal_a and modal_b:
            label = STEP_LABELS[int(step) - 1] if 1 <= int(step) <= 8 else f"step {step}"
            reasons.append(
                f"The drafts diverged at step {step} ({label.lower()}): {_clip(modal_a)} against {_clip(modal_b)}."
            )
            mark = mark or f"{label.lower()} contested across drafts"
        else:
            reasons.append("The repeated drafts diverged on this candidate.")
            mark = mark or "drafts diverged"

    # Confirmed
    lane = str(entry.get("lane") or "")
    if not reasons and lane == "CONFIRMED":
        reasons.append(
            "Judged valid, fires normally against this snapshot, and every draft agreed. Routine, not verified."
        )
        mark = mark or "drafts agreed"

    if not reasons:
        # A lane with no explicable cause must say so rather than show a blank.
        reasons.append("no routing reason recorded")
        mark = mark or "no routing reason recorded"

    return reasons, mark


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))
    return str(value)


def _profile_evidence(bundle: dict, entry: dict) -> EvidenceRef | None:
    profiles = {**(bundle.get("lhs_profiles") or {}), **(bundle.get("rhs_profiles") or {})}
    if not profiles:
        return None
    predicate = str(entry.get("formal_predicate") or "").upper()
    wants_not_null = "IS NOT NULL" in predicate

    facts, adverse_any = [], False
    for column in sorted(profiles):
        prof = profiles[column] or {}
        null_rate = prof.get("null_rate")
        adverse = bool(wants_not_null and isinstance(null_rate, (int, float)) and null_rate > 0)
        adverse_any = adverse_any or adverse
        facts.append(Fact(f"{column} · null rate", _fmt(null_rate), adverse))
        facts.append(Fact(f"{column} · distinct", _fmt(prof.get("distinct_count"))))
        facts.append(Fact(f"{column} · semantic type", _fmt(prof.get("inferred_semantic_type"))))

    return EvidenceRef(
        kind="profile",
        stance="objects" if adverse_any else "supports_weakly",
        title=EVIDENCE_TITLE["profile"],
        body=(
            "The column statistics this candidate was mined from: how often values are missing, "
            "how many distinct values the snapshot holds, and the semantic type inferred for each "
            "column."
        ),
        caution=(
            "A profile describes this snapshot only. A null rate of zero here does not establish "
            "that the column can never be null."
        ),
        facts=facts,
        artefact="01_profiling_pack.json · 07_l2_context_bundles.json",
    )


def _dependency_evidence(bundle: dict) -> EvidenceRef | None:
    signal = bundle.get("signal") or {}
    support = signal.get("support") or {}
    if not signal:
        return None
    rate = support.get("support_rate")
    ref = signal.get("l1_ref") or {}
    conflicting = ref.get("conflicting_groups")

    if isinstance(rate, (int, float)) and rate >= 1.0:
        stance = "supports"
    elif isinstance(rate, (int, float)) and rate >= 0.98:
        stance = "supports_weakly"
    else:
        stance = "supports_weakly"
    if isinstance(conflicting, (int, float)) and conflicting > 0:
        stance = "supports_weakly"

    facts = [
        Fact("signal", _fmt(signal.get("signal_type"))),
        Fact("source", _fmt(signal.get("source"))),
        Fact("support rate", _fmt(rate)),
        Fact("metric", f"{_fmt(support.get('metric'))} = {_fmt(support.get('metric_value'))}"),
    ]
    # Only a signal with a left-hand side is a dependency. A completeness or range
    # signal has none, and labelling it "∅ → column" would misdescribe it.
    lhs = [str(c) for c in (signal.get("lhs") or [])]
    if lhs and signal.get("rhs"):
        facts.insert(0, Fact("dependency", f"{' + '.join(lhs)} → {signal.get('rhs')}"))
    elif signal.get("rhs"):
        facts.insert(0, Fact("column", str(signal.get("rhs"))))
    if ref:
        facts.append(Fact("algorithm", _fmt(ref.get("algorithm"))))
        facts.append(Fact("groups", _fmt(ref.get("n_groups"))))
        facts.append(
            Fact(
                "conflicting groups",
                _fmt(conflicting),
                adverse=bool(isinstance(conflicting, (int, float)) and conflicting > 0),
            )
        )
    if support.get("g1") is not None:
        facts.append(Fact("g1 error", _fmt(support.get("g1")), adverse=True))

    dependency = bool(lhs and signal.get("rhs"))
    return EvidenceRef(
        kind="dependency",
        stance=stance,
        title=EVIDENCE_TITLE["dependency"] if dependency else "Mined signal",
        body=(
            "The mined signal that made this candidate exist, with the share of rows it holds for "
            "and the number of groups that contradict it."
            if dependency
            else "The symbolic signal that made this candidate exist, and the statistic it was measured "
            "from. It relates no two columns: this is a single-column signal."
        ),
        caution=(
            "Support measures how often the pattern holds in this snapshot, not whether it is a "
            "constraint. A dependency can hold perfectly and still be a coincidence."
        ),
        facts=facts,
        artefact=f"07_l2_context_bundles.json · {signal.get('signal_id') or ''}",
    )


def _examples_evidence(bundle: dict) -> EvidenceRef | None:
    samples = bundle.get("row_samples") or []
    if not samples:
        return None
    tiers = Counter(str(s.get("tier") or "?") for s in samples)
    residual = int(tiers.get("residual", 0)) + int(tiers.get("boundary", 0))
    facts = [
        Fact(f"{tier} rows", str(count), adverse=tier in ("residual", "boundary"))
        for tier, count in sorted(tiers.items())
    ]
    notes = [str(s.get("note") or "") for s in samples if s.get("note")][:3]
    for i, note in enumerate(notes, start=1):
        facts.append(Fact(f"note {i}", note))

    return EvidenceRef(
        kind="examples",
        stance="objects" if residual else "supports_weakly",
        title=EVIDENCE_TITLE["examples"],
        body=(
            "Rows drawn from the table to show the assistant what the candidate looks like in "
            "practice: modal rows that fit the pattern, and boundary or residual rows that sit "
            "against it."
        ),
        caution=(
            "These rows were sampled, not exhaustively checked. Their absence of violations is "
            "not evidence that none exist — run a violation preview for that."
        ),
        facts=facts,
        artefact="07_l2_context_bundles.json · row_samples",
    )


def _drafts_evidence(drafts: list[dict], stability: Stability, entry: dict) -> EvidenceRef:
    """Confidence is decomposed here: the count describes the drafts, not the rule."""
    validities = Counter(str(d.get("validity") or "") for d in drafts if d.get("validity"))
    modal_validity = validities.most_common(1)[0][0] if validities else ""
    predicates = {str(d.get("formal_predicate") or "") for d in drafts if d.get("formal_predicate")}

    if modal_validity == "invalid":
        stance = "objects"
    elif stability.n_drafts and stability.n_agree == stability.n_drafts:
        stance = "supports"
    else:
        stance = "supports_weakly"

    facts = [
        Fact("drafts recorded", str(stability.n_drafts)),
        Fact("agree on the predicate", str(stability.n_agree), adverse=stability.n_agree < stability.n_drafts),
        Fact("distinct predicates proposed", str(len(predicates)), adverse=len(predicates) > 1),
    ]
    if stability.n_unparsed:
        facts.append(Fact("drafts that failed to parse", str(stability.n_unparsed), adverse=True))
    for verdict, count in sorted(validities.items()):
        facts.append(Fact(f"judged {verdict}", str(count), adverse=verdict != "valid"))
    split_steps = [STEP_LABELS[i - 1] for i in range(1, 9) if stability.is_split(i)]
    if split_steps:
        facts.append(Fact("split at", ", ".join(s.lower() for s in split_steps), adverse=True))

    return EvidenceRef(
        kind="drafts",
        stance=stance,
        title=EVIDENCE_TITLE["drafts"],
        body=(
            f"The assistant reasoned about this candidate {stability.n_drafts} independent times. "
            f"{stability.label} on the executable form."
        ),
        caution=(
            "Agreement is reported as a count of drafts, not a probability that the rule is "
            "correct. Drafts can agree and still be wrong together."
        ),
        facts=facts,
        artefact=str(entry.get("tab_cot_reasoning_ref") or ""),
    )


def _prior_run_evidence(prior: dict) -> EvidenceRef:
    verdict = str(prior.get("last_verdict") or "")
    facts = [
        Fact("last verdict", verdict or "—", adverse=verdict == "rejected"),
        Fact("runs seen", _fmt(prior.get("n_runs_seen"))),
        Fact("last seen as", _fmt(prior.get("last_seen_rule_id"))),
    ]
    if prior.get("rejected_on"):
        facts.append(Fact("rejected on", str(prior["rejected_on"]), adverse=True))
    if prior.get("correction"):
        facts.append(Fact("your correction", json.dumps(prior["correction"], default=str)))

    return EvidenceRef(
        kind="prior_run",
        stance="objects" if verdict == "rejected" else "supports_weakly",
        title=EVIDENCE_TITLE["prior_run"],
        body=(
            "A rule with the same signature — same table, columns, and family — was reviewed in an "
            "earlier run of this workspace, and your decision was carried forward."
        ),
        caution=(
            "A prior decision was made against a prior snapshot. The data may have changed since, "
            "which is why the carried-over verdict is a default you can override."
        ),
        facts=facts,
        artefact="l2_review_memory.json",
    )


def _documentation_evidence(notes: str, domain: str) -> EvidenceRef:
    return EvidenceRef(
        kind="documentation",
        stance="supports_weakly",
        title=EVIDENCE_TITLE["documentation"],
        body=notes,
        caution=(
            "Documentation states intent, not what the data does. Where the two disagree, the "
            "violation preview is the authority on behaviour."
        ),
        facts=[Fact("inferred domain", domain or "—")],
        artefact="07_l2_meta.json · domain_human_notes",
    )


_cache: dict[str, tuple[tuple, Workspace]] = {}


def _cache_key(run_dir: Path) -> tuple:
    """Invalidate on any artefact the workspace reads."""
    parts = []
    for name in ("07_l2_human_review.json", "07_l2_context_bundles.json", "l2_review_memory.json", "07_l2_meta.json"):
        path = run_dir / name
        parts.append(path.stat().st_mtime_ns if path.exists() else 0)
    return tuple(parts)


def load_workspace(run_id: str, *, force: bool = False) -> Workspace | None:
    """Every candidate in a run, with evidence, audit trace, and lane reasons."""
    run_dir = config.RUNS_ROOT / run_id
    review = read_json(run_dir / "07_l2_human_review.json", default=None)
    if not isinstance(review, dict) or not review.get("rules"):
        return None

    key = _cache_key(run_dir)
    if not force and run_id in _cache and _cache[run_id][0] == key:
        return _cache[run_id][1]

    bundles_doc = read_json(run_dir / "07_l2_context_bundles.json", default={}) or {}
    bundles = {str(b.get("bundle_id")): b for b in (bundles_doc.get("bundles") or [])}
    meta = read_json(run_dir / "07_l2_meta.json", default={}) or {}
    memory = l2memory.load_memory(run_dir)
    report = read_json(run_dir / "00_ingest_report.json", default={}) or {}
    tables = report.get("tables") or [{}]
    human_notes = str(meta.get("domain_human_notes") or "").strip()
    domain = str(meta.get("domain_inferred") or "unknown")

    candidates: list[Candidate] = []
    for entry in review["rules"]:
        rule_id = str(entry.get("rule_id") or "")
        ref = str(entry.get("tab_cot_reasoning_ref") or "")
        bundle_id = Path(ref).stem if ref else ""
        bundle = bundles.get(bundle_id) or {}
        signal = bundle.get("signal") or {}

        drafts, n_unparsed = load_drafts(run_dir, ref)
        stability = stability_of(drafts, n_unparsed)
        audit = audit_of(drafts, stability, bundle, entry)

        prior = l2memory.lookup(memory, entry)
        reasons, mark = lane_reasons_of(entry, prior)

        form = structured.parse(entry, signal)
        contested = structured.contested_fields([str(d.get("formal_predicate") or "") for d in drafts])

        evidence = [
            e
            for e in (
                _profile_evidence(bundle, entry),
                _dependency_evidence(bundle) if signal else None,
                _examples_evidence(bundle),
                _drafts_evidence(drafts, stability, entry) if drafts else None,
                _prior_run_evidence(prior) if prior else None,
                # Only when the run actually carries notes. A mocked provenance claim
                # is the one thing reviewers will catch, so an absent source is absent.
                _documentation_evidence(human_notes, domain) if human_notes else None,
            )
            if e is not None
        ]

        candidates.append(
            Candidate(
                rule_id=rule_id,
                natural_language=str(entry.get("natural_language") or ""),
                family=str(entry.get("family") or entry.get("signal_source") or ""),
                display_family=taxonomy.display_family(str(entry.get("family") or "")),
                columns=[str(c) for c in (entry.get("columns") or [])],
                predicate=str(entry.get("formal_predicate") or ""),
                lane=taxonomy.assign_lane(entry),
                lane_reasons=reasons,
                mark=mark,
                stability=stability,
                form=form,
                contested=contested,
                source=str(signal.get("source") or ("L2" if entry.get("rule_type") == "CONJECTURED" else "L0")),
                severity=str(entry.get("severity") or "MONITOR"),
                interestingness=float(entry.get("interestingness_score") or 0.0),
                table=str(entry.get("table") or ""),
                evidence=evidence,
                audit=audit,
                prior_run=prior,
                reasoning_ref=ref,
                bundle_id=bundle_id,
                original_predicate=str(entry.get("original_formal_predicate") or ""),
                original_nl=str(entry.get("original_natural_language") or ""),
                corrected=bool(entry.get("corrected")),
                raw=entry,
            )
        )

    # The least-settled candidates read first: that is the triage claim, and it has
    # to hold on the candidate list itself so any filtered view inherits it.
    candidates.sort(
        key=lambda c: (
            LANES.index(c.lane) if c.lane in LANES else len(LANES),
            c.stability.n_agree / c.stability.n_drafts if c.stability.n_drafts else 1.0,
            -c.interestingness,
            c.rule_id,
        )
    )

    by_lane: dict[str, list[Candidate]] = {lane: [] for lane in LANES}
    for candidate in candidates:
        by_lane.setdefault(candidate.lane, []).append(candidate)

    workspace = Workspace(
        run_id=run_id,
        table_id=str(tables[0].get("table_id") or ""),
        table_name=str(tables[0].get("table_name") or ""),
        rows=int(tables[0].get("row_count") or 0),
        domain=domain,
        candidates=candidates,
        by_lane=by_lane,
        generated_by=str(review.get("generated_by") or "the assistant"),
        human_notes=human_notes,
    )
    _cache[run_id] = (key, workspace)
    return workspace


def handback_note(workspace: Workspace) -> dict:
    """What it did, what it could not settle, and what it is not asking for.

    A dashboard reports totals; an assistant reports what it could not do. All
    three moves are required, and every number comes from the run.
    """
    counts = workspace.counts
    total = len(workspace.candidates)
    needs = workspace.by_lane.get("NEEDS_JUDGMENT") or []

    did = (
        f"I finished the audit for {workspace.table_name or 'this table'} and I am handing back "
        f"{total} candidate{'' if total == 1 else 's'}. {counts['CONFIRMED']} are routine and "
        f"batched under Higher support. {counts['SUPPRESSED']} are deferred as redundant or suspected "
        f"vacuous, still promotable."
    )

    unsettled, chips_extra = "", ""
    if needs:
        worst = needs[0]
        axis = worst.raw.get("disagreement_axis") or {}
        step, modal_a, modal_b = axis.get("step"), axis.get("modal_a"), axis.get("modal_b")
        if step and modal_a and modal_b:
            label = STEP_LABELS[int(step) - 1].lower() if 1 <= int(step) <= 8 else f"step {step}"
            unsettled = (
                f"What I could not settle: {worst.rule_id}. Of my {worst.stability.n_drafts} drafts, "
                f"{worst.stability.n_drafts - worst.stability.n_agree} read the {label} differently — "
                f"{_clip(modal_a, 90)} against {_clip(modal_b, 90)}."
            )
            chips_extra = f"{label} contested"
        else:
            unsettled = (
                f"What I could not settle: {worst.rule_id}. {worst.stability.label} on its "
                f"executable form, and I could not resolve the rest."
            )
            chips_extra = "drafts diverged"
    else:
        unsettled = (
            "What I could not settle: nothing is waiting on your judgment in this run. That is a "
            "statement about my drafts agreeing, not about the rules being right."
        )

    not_asking = (
        "I have drafted a predicate for each candidate, but I have not previewed any of them and I "
        "am not proposing to keep them. Sealing is yours."
    )

    chips = [f"{total} candidates", f"{counts['CONFIRMED']} higher support"]
    if chips_extra:
        chips.append(chips_extra)

    return {"did": did, "unsettled": unsettled, "not_asking": not_asking, "chips": chips}
