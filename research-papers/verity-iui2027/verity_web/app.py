# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Routes for the VERITY review workspace.

Two kinds of endpoint:

* **Screens** render a full frame — workspace, inspection, authoring, seal, bench.
* **Fragments** (``_apparatus``, ``_step``, ``_node``, ``_preview``) return a slice
  of HTML that ``app.js`` swaps in place. Selecting a candidate, walking a trace
  step, or picking a graph node must not reload the page or jump the scroll, which
  is what makes the interface read as an instrument rather than a series of pages.

Two rules hold at every branch: no state changes without a reviewer action
(opening evidence is logged but changes nothing), and nothing is deleted
(suppressed candidates stay inspectable and promotable).
"""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_web import (
    adapters,
    analytics,
    authoring,
    config,
    pipeline,
    reviewlog,
    runs,
    seal,
    stages,
)
from verity_web import (
    preview as preview_mod,
)
from verity_web import (
    session as session_mod,
)

if TYPE_CHECKING:
    from flask.typing import ResponseReturnValue
    from werkzeug.exceptions import HTTPException


def create_app() -> Flask:
    """Build the Flask app with every screen and fragment route registered."""
    app = Flask(__name__)
    # Signs flash-message cookies only. A fresh key per process means a restart
    # drops pending flash messages, which is harmless here.
    app.secret_key = secrets.token_hex(32)
    app.jinja_env.trim_blocks = True
    app.jinja_env.lstrip_blocks = True
    _register(app)
    return app


def _workspace_or_404(run_id: str) -> adapters.Workspace:
    workspace = adapters.load_workspace(run_id)
    if workspace is None:
        abort(404, "This run has no candidate list yet. Run the pipeline first.")
    return workspace


def _candidate_or_404(workspace: adapters.Workspace, rule_id: str) -> adapters.Candidate:
    candidate = workspace.get(rule_id)
    if candidate is None:
        abort(404, f"No candidate {rule_id} in this run.")
    return candidate


def _lane_of(state: reviewlog.ReviewState, candidate: adapters.Candidate) -> str:
    """The reviewer's lane override wins over the routing default."""
    return state.lane_overrides.get(candidate.rule_id) or candidate.lane


def _lane_members(workspace: adapters.Workspace, state: reviewlog.ReviewState, lane: str) -> list[adapters.Candidate]:
    members = [c for c in workspace.candidates if _lane_of(state, c) == lane]

    def _agreement_key(candidate: adapters.Candidate) -> tuple[int, float, int, float, str]:
        stability = candidate.stability
        ratio = (stability.n_agree / stability.n_drafts) if stability.n_drafts else 0.0
        # Nothing is removed, but a rule already rejected should not sit between
        # two the reviewer has yet to decide: it sinks to the end of the lane.
        rank = 0 if state.action_of(candidate.rule_id) == "reject" else 1
        return (rank, ratio, stability.n_agree, candidate.interestingness, candidate.rule_id)

    return sorted(members, key=_agreement_key, reverse=True)


#: The execution report, as the pipeline's stage 7 writes it.
EXECUTION_REPORT = "08_violation_report.json"

#: Reading order for execution statuses: what needs attention comes first.
_STATUS_ORDER = {"FAIL": 0, "ERROR": 1, "NOT_EXECUTABLE": 2, "PASS": 3}

#: How each status reads as a tag, reusing the review tags so one vocabulary of
#: colour covers both screens.
STATUS_TAG = {
    "PASS": "keep",
    "FAIL": "modify",
    "NOT_EXECUTABLE": "unvisited",
    "ERROR": "reject",
}


def _execution_report(run_id: str) -> dict | None:
    """The violation report on disk, or None when stage 7 has not run."""
    from verity_web.repo import read_json

    report = read_json(config.RUNS_ROOT / run_id / EXECUTION_REPORT, default=None)
    return report if isinstance(report, dict) else None


#: Lane of work in progress rather than of candidates. It lists every live draft,
#: including reviewer-added rules, which belong to no mined lane: an unapproved
#: addition blocks the seal, and this lane is where the reviewer can see it.
DRAFTS_LANE = "DRAFTS"


def _draft_rows(workspace: adapters.Workspace, state: reviewlog.ReviewState) -> list[dict]:
    """Every live draft: reviewer additions first, then mined rules being modified."""
    additions = [r for r in state.additions if r in state.drafts]
    others = [r for r in state.drafts if r not in state.additions]
    rows = []
    for rule_id in [*additions, *others]:
        draft = state.drafts[rule_id]
        candidate = workspace.get(rule_id)
        preview = state.preview_of(rule_id)
        rows.append(
            {
                "rule_id": rule_id,
                "added": rule_id in state.additions,
                "natural_language": draft.natural_language or (candidate.natural_language if candidate else ""),
                "predicate": draft.predicate,
                "version": draft.version,
                "approved": state.is_approved(rule_id),
                "unverified": state.approved_without_evidence(rule_id),
                "preview": preview,
                "blocked": not state.can_approve(rule_id),
                "unexecutable": state.preview_unexecutable(rule_id),
                "lane": _lane_of(state, candidate) if candidate is not None else "",
            }
        )
    return rows


def _lane_counts(workspace: adapters.Workspace, state: reviewlog.ReviewState) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys(adapters.LANES, 0)
    for candidate in workspace.candidates:
        counts[_lane_of(state, candidate)] = counts.get(_lane_of(state, candidate), 0) + 1
    return counts


def _resolved_count(workspace: adapters.Workspace, state: reviewlog.ReviewState) -> int:
    return sum(1 for c in workspace.candidates if state.resolved(c.rule_id))


def _blocking(workspace: adapters.Workspace, state: reviewlog.ReviewState) -> list[dict]:
    """Everything that stands between the reviewer and a seal, each saying why."""
    return seal.blocking_list(workspace, state)


def _next_unresolved(members: list[adapters.Candidate], state: reviewlog.ReviewState, after: str) -> str:
    """The candidate a verdict advances to: next unresolved in lane order, wrapping."""
    ids = [c.rule_id for c in members]
    if not ids:
        return ""
    start = ids.index(after) + 1 if after in ids else 0
    ordered = ids[start:] + ids[:start]
    for rule_id in ordered:
        if not state.resolved(rule_id):
            return rule_id
    return ids[min(start, len(ids) - 1)]


def _selection(members: list[adapters.Candidate], requested: str | None, state: reviewlog.ReviewState) -> str:
    """Where a screen opens: what was asked for, else where the reviewer left off.

    Falling back to the top of the list makes every return trip start on a rule
    that is usually already decided, so the last-touched candidate comes first and
    the first *undecided* one comes before the mere top of the lane.
    """
    ids = [c.rule_id for c in members]
    if not ids:
        return ""
    if requested in ids:
        return requested
    if state.last_rule in ids:
        return state.last_rule
    return next((r for r in ids if not state.resolved(r)), ids[0])


def _resume_lane(state: reviewlog.ReviewState, workspace: adapters.Workspace, requested: str | None) -> str:
    """The lane a screen opens on: the asked-for one, else the last one worked in."""
    if requested in adapters.LANES:
        return requested
    last = workspace.get(state.last_rule) if state.last_rule else None
    return _lane_of(state, last) if last is not None else "NEEDS_JUDGMENT"


def _apparatus_context(
    workspace: adapters.Workspace,
    state: reviewlog.ReviewState,
    candidate: adapters.Candidate | None,
    members: list[adapters.Candidate] | None = None,
) -> dict:
    """Up to four numbered notes, in a fixed order: evidence, lane reason, draft dissent, caution.

    The fourth note is a reviewer note instead of a caution when the candidate has a prior run.
    """
    if candidate is None:
        return {"candidate": None, "notes": []}

    notes: list[dict] = []
    evidence = candidate.evidence_by_kind("dependency") or candidate.evidence_by_kind("profile")
    if evidence is not None:
        notes.append(
            {
                "kind": "Evidence",
                "body": evidence.body,
                "provenance": evidence.artefact,
            }
        )
    notes.append(
        {
            "kind": "Why this lane",
            "body": " ".join(candidate.lane_reasons),
            "provenance": f"lane policy · default {adapters.LANE_LABEL[candidate.lane].lower()}",
        }
    )
    drafts = candidate.evidence_by_kind("drafts")
    if drafts is not None:
        split = [adapters.STEP_LABELS[i - 1].lower() for i in range(1, 9) if candidate.stability.is_split(i)]
        notes.append(
            {
                "kind": "Dissent among drafts",
                "body": (
                    f"{candidate.stability.label} on the executable form"
                    + (f", but they split at {', '.join(split)}." if split else ", and no step divided them.")
                ),
                "provenance": candidate.reasoning_ref,
            }
        )
    tail = (
        candidate.evidence_by_kind("prior_run")
        or candidate.evidence_by_kind("examples")
        or candidate.evidence_by_kind("profile")
    )
    if tail is not None:
        notes.append(
            {
                "kind": "Reviewer note" if tail.kind == "prior_run" else "Caution",
                "body": tail.caution,
                "provenance": tail.artefact,
            }
        )

    thesis = candidate.lane_reasons[0] if candidate.lane_reasons else ""
    # The note number is the ledger row number, so the apparatus reads as an
    # annotation on the numbered proposition the reviewer just clicked.
    ordered = members if members is not None else _lane_members(workspace, state, _lane_of(state, candidate))
    return {
        "candidate": candidate,
        "notes": notes[:4],
        "thesis": thesis,
        "note_number": next((i + 1 for i, c in enumerate(ordered) if c.rule_id == candidate.rule_id), 1),
        "draft": state.draft_of(candidate.rule_id),
        "preview": state.preview_of(candidate.rule_id),
    }


def _analytics_common(run_id: str) -> dict:
    """Header context for a screen that must work before candidates exist.

    The analytics screens are useful during the pipeline run — before there is any
    candidate list to review — so they fall back to the ingest report for identity
    rather than requiring a workspace.
    """
    workspace = adapters.load_workspace(run_id)
    if workspace is None:
        summary = runs.summarise(run_id)
        workspace = adapters.Workspace(
            run_id=run_id,
            table_id=summary.table_id if summary else "",
            table_name=summary.table_name if summary else "",
            rows=summary.rows if summary else 0,
            domain="",
            candidates=[],
            by_lane={lane: [] for lane in adapters.LANES},
            generated_by="",
        )
    state = reviewlog.reduce_state(run_id)
    return _common(run_id, workspace, state)


def _common(run_id: str, workspace: adapters.Workspace, state: reviewlog.ReviewState) -> dict:
    stage_states = stages.stage_states(run_id, with_logs=True)
    return {
        "run_id": run_id,
        "ws": workspace,
        "state": state,
        "stage_states": stage_states,
        "resume_summary": stages.resume_summary(stage_states),
        "pipeline_version": PIPELINE_VERSION,
        "lane_labels": adapters.LANE_LABEL,
        "lane_policy": adapters.LANE_POLICY,
        "step_labels": adapters.STEP_LABELS,
        "lanes": adapters.LANES,
        "n_events": state.n_events,
        # The report screen is only reachable once stage 7 has produced one.
        "has_report": (config.RUNS_ROOT / run_id / EXECUTION_REPORT).is_file(),
        "status_tag": STATUS_TAG,
    }


def _form_float(name: str, default: float, *, lo: float, hi: float) -> float:
    try:
        value = float(request.form.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(max(value, lo), hi)


def _form_int(name: str, default: int, *, lo: int, hi: int) -> int:
    try:
        value = int(request.form.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(max(value, lo), hi)


def _register(app: Flask) -> None:

    @app.get("/")
    def run_list() -> ResponseReturnValue:
        return render_template(
            "run_list.html",
            runs=runs.list_runs(),
            pipeline_version=PIPELINE_VERSION,
            seed=config.DEFAULT_SEED,
        )

    @app.post("/run/<run_id>/delete")
    def delete_run(run_id: str) -> ResponseReturnValue:
        if not runs.delete(run_id):
            abort(404, "No such run.")
        flash(f"Deleted run {run_id[:8]}.")
        return redirect(url_for("run_list"))

    @app.post("/ingest")
    def ingest_route() -> ResponseReturnValue:
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            flash("Choose a table file to ingest.")
            return redirect(url_for("run_list"))
        seed = request.form.get("seed", type=int) or config.DEFAULT_SEED
        try:
            run_id = runs.ingest(upload.read(), upload.filename, seed)
        except Exception as exc:
            flash(f"Ingest failed: {exc}")
            return redirect(url_for("run_list"))
        return redirect(url_for("pipeline_screen", run_id=run_id))

    @app.get("/run/<run_id>/pipeline")
    def pipeline_screen(run_id: str) -> ResponseReturnValue:
        summary = runs.summarise(run_id)
        if summary is None:
            abort(404, "No such run.")
        stage_states = stages.stage_states(run_id, with_logs=True)
        startable = {s.stage_id: pipeline.can_start(run_id, s.stage_id) for s in stage_states}
        stage_states_by_id = {s.stage_id: s.state for s in stage_states}
        from verity_web import charts

        l2_config = pipeline.load_l2_config(run_id)

        return render_template(
            "pipeline.html",
            run_id=run_id,
            summary=summary,
            stage_states=stage_states,
            startable=startable,
            n_sealed=sum(1 for s in stage_states if s.state == stages.SEALED),
            progress_svg=lambda s: charts.progress(s.fraction, label=s.title, width=300),
            resume_summary=stages.resume_summary(stage_states),
            pipeline_version=PIPELINE_VERSION,
            has_candidates=bool(summary.n_candidates),
            # Exporting packages a sealed pack, so the control waits for one.
            sealed=stage_states_by_id.get("stage_human_review") == stages.SEALED,
            llm_ready=bool(config.llm_settings()["api_key"]),
            l2_config=l2_config,
        )

    @app.post("/run/<run_id>/stage1-config")
    def save_stage1_config(run_id: str) -> ResponseReturnValue:
        summary = runs.summarise(run_id)
        if summary is None:
            abort(404, "No such run.")

        from verity_builder.profiling.level1.schemas import ALL_FAMILIES

        enabled = [f for f in request.form.getlist("enabled_families") if str(f).upper() in ALL_FAMILIES] or sorted(
            ALL_FAMILIES
        )
        stage1_config = {
            "afd_epsilon": _form_float("afd_epsilon", 0.03, lo=0.01, hi=0.05),
            "pfd_per_value_min": _form_float("pfd_per_value_min", 0.95, lo=0.90, hi=0.99),
            "support_min": _form_float("support_min", 0.98, lo=0.90, hi=1.0),
            "tale_top_k": _form_int("tale_top_k", 50, lo=1, hi=200),
            "dc_g1_max": _form_float("dc_g1_max", 0.03, lo=0.01, hi=0.05),
            "enabled_families": sorted(enabled),
            "threads": _form_int("threads", 0, lo=0, hi=64),
            "profile_max_rows": _form_int("profile_max_rows", 50_000, lo=0, hi=10_000_000),
        }
        pipeline.save_stage1_config(run_id, stage1_config)
        flash("Stage 1 configuration saved.")
        return redirect(url_for("pipeline_screen", run_id=run_id))

    @app.post("/run/<run_id>/l2-config")
    def save_l2_config(run_id: str) -> ResponseReturnValue:
        summary = runs.summarise(run_id)
        if summary is None:
            abort(404, "No such run.")

        oracle_model = request.form.get("oracle_model", "").strip() or config.llm_settings()["model"]
        l2_config = {
            "oracle_model": oracle_model,
            "temperature": _form_float("temperature", 0.7, lo=0.0, hi=1.0),
            "max_workers": _form_int("max_workers", 8, lo=1, hi=64),
            "domain_override": request.form.get("domain_override", "").strip(),
            "data_notes": request.form.get("data_notes", "").strip(),
            "n_self_consistency": _form_int("n_self_consistency", 15, lo=1, hi=30),
            "max_signals": _form_int("max_signals", 200, lo=1, hi=5000),
            "token_budget_per_bundle": _form_int("token_budget_per_bundle", 2048, lo=256, hi=16384),
            "oracle_max_tokens": _form_int("oracle_max_tokens", 16_384, lo=1024, hi=1_000_000),
            "time_budget_s": _form_int("time_budget_s", 0, lo=0, hi=21600),
        }
        # Settings the form does not expose (batch_size, sampling quotas, the
        # confidence bands, alpha/beta) stay at the engine default, which
        # load_l2_config fills in for keys the saved file omits.
        pipeline.save_l2_config(run_id, l2_config)
        flash("L2 configuration saved.")
        return redirect(url_for("pipeline_screen", run_id=run_id))

    @app.post("/run/<run_id>/stage/<stage_id>")
    def run_stage(run_id: str, stage_id: str) -> ResponseReturnValue:
        error = pipeline.start(run_id, stage_id, request.form.get("seed", type=int))
        if error:
            flash(error)
        return redirect(url_for("pipeline_screen", run_id=run_id))

    @app.get("/run/<run_id>/stages.json")
    def stages_json(run_id: str) -> ResponseReturnValue:
        stage_states = stages.stage_states(run_id, with_logs=True)
        n_stages = len(stage_states) or 1
        n_sealed = sum(1 for s in stage_states if s.state == stages.SEALED)
        return jsonify(
            {
                "summary": stages.resume_summary(stage_states),
                "running": any(s.active for s in stage_states),
                "overall": {"sealed": n_sealed, "total": n_stages, "pct": round(n_sealed / n_stages * 100, 1)},
                "stages": [
                    {
                        "num": s.num,
                        "id": s.stage_id,
                        "title": s.title,
                        "state": s.state,
                        "active": s.active,
                        "display_state": s.display_state,
                        "hash": s.hash,
                        "created_at": s.created_at,
                        "reason": s.reason,
                        "elapsed": round(s.elapsed),
                        "log": s.log,
                        # None when the stage names a phase but reports no count — the
                        # client shows a sweep rather than inventing a percentage.
                        "fraction": s.fraction,
                        "done": s.done,
                        "total": s.total,
                        "progress_text": s.progress_text,
                        "subfraction": s.subfraction,
                        "subdone": s.subdone,
                        "subtotal": s.subtotal,
                        "subtext": s.subtext,
                    }
                    for s in stage_states
                ],
            }
        )

    @app.get("/run/<run_id>/symbolic")
    def symbolic_screen(run_id: str) -> ResponseReturnValue:
        if runs.summarise(run_id) is None:
            abort(404, "No such run.")
        return render_template(
            "analytics.html",
            which="symbolic",
            eyebrow="Stages 1–4 · deterministic",
            heading="Symbolic pipeline",
            lede="What profiling and dependency mining measured, with no model involved. These "
            "are the signals every candidate is built from, and the evidence the inspection "
            "surface links back to.",
            data=analytics.symbolic(run_id),
            snap=analytics.snapshot(run_id),
            **_analytics_common(run_id),
        )

    @app.get("/run/<run_id>/neuro")
    def neuro_screen(run_id: str) -> ResponseReturnValue:
        if runs.summarise(run_id) is None:
            abort(404, "No such run.")
        return render_template(
            "analytics.html",
            which="neuro",
            eyebrow="Stage 5 · L2 · model-assisted",
            heading="Neuro pipeline",
            lede="What the assistant did with those signals — the domain it inferred, the context "
            "it was given, how far its repeated drafts agreed at each audit step, and the "
            "scores that order your queue.",
            data=analytics.neuro(run_id),
            **_analytics_common(run_id),
        )

    @app.get("/run/<run_id>/columns")
    def columns_screen(run_id: str) -> ResponseReturnValue:
        if runs.summarise(run_id) is None:
            abort(404, "No such run.")
        available = analytics.symbolic(run_id).get("columns") or []
        column = request.args.get("column") or (available[0] if available else "")
        return render_template(
            "columns.html",
            column=column,
            columns=available,
            d=analytics.column_dossier(run_id, column),
            **_analytics_common(run_id),
        )

    @app.post("/run/<run_id>/export")
    def export_bundle(run_id: str) -> ResponseReturnValue:
        """Build the instance bundle and send it back as a download.

        The bundle is assembled by ``verity_builder.export``, so its member names
        and layout are a property of the pipeline rather than of this interface.
        """
        from verity_web.repo import read_json

        run_dir = config.RUNS_ROOT / run_id
        sealed = read_json(run_dir / seal.ARTEFACT_L2_SEALED_PACK, default=None)
        if not isinstance(sealed, dict) or not sealed.get("sealed"):
            flash("Seal the rule pack before exporting: a bundle records a sealed pack.")
            return redirect(url_for("pipeline_screen", run_id=run_id))

        from verity_builder.export import build_zip

        blob = build_zip(run_dir, sealed, _execution_report(run_id))

        # Also written to disk, because that is the only durable signal the
        # pipeline screen can read to report the Export stage done on a reload.
        out_dir = config.EXPORT_DIR / run_id[:8]
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{run_id[:8]}_instance.zip").write_bytes(blob)
        except OSError:
            pass

        reviewlog.append(run_id, "export", n_rules=len(sealed.get("rules") or []))
        # Return to the page rather than answering with the file. A download reply
        # leaves the browser on a stale pipeline screen, so the Export stage still
        # reads unfinished until the reviewer reloads by hand. The bundle is on
        # disk; the card offers it as a download link once it is there.
        flash(f"Exported {len(sealed.get('rules') or [])} rules to exports/{run_id[:8]}/{run_id[:8]}_instance.zip")
        return redirect(url_for("pipeline_screen", run_id=run_id))

    @app.get("/run/<run_id>/export/download")
    def export_download(run_id: str) -> ResponseReturnValue:
        path = config.EXPORT_DIR / run_id[:8] / f"{run_id[:8]}_instance.zip"
        if not path.is_file():
            abort(404, "No export bundle for this run yet.")
        return send_file(path, mimetype="application/zip", as_attachment=True, download_name=path.name)

    @app.get("/run/<run_id>/execution")
    def execution_report(run_id: str) -> ResponseReturnValue:
        """What the sealed pack did against the snapshot, rule by rule."""
        if runs.summarise(run_id) is None:
            abort(404, "No such run.")
        report = _execution_report(run_id)
        if report is None:
            abort(404, "Rule execution has not been run for this run yet.")

        verdicts = sorted(
            report.get("verdicts") or [],
            # Worst first: what failed, then what could not run, then what passed —
            # and inside each, the rules that flag the most rows.
            key=lambda v: (_STATUS_ORDER.get(str(v.get("status")), 3), -int(v.get("n_violations") or 0)),
        )
        state = reviewlog.reduce_state(run_id)
        return render_template(
            "execution.html",
            report=report,
            verdicts=verdicts,
            status_order=[s for s in _STATUS_ORDER if report.get("counts_by_status", {}).get(s)],
            unverified=state.unverified,
            **_analytics_common(run_id),
        )

    @app.get("/run/<run_id>")
    def workspace(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        drafts = _draft_rows(ws, state)
        requested_lane = request.args.get("lane")
        if requested_lane == DRAFTS_LANE:
            lane = DRAFTS_LANE
            members = []
        else:
            lane = _resume_lane(state, ws, requested_lane)
            members = _lane_members(ws, state, lane)
        selected_id = _selection(members, request.args.get("rule"), state)
        selected = ws.get(selected_id) if selected_id else None

        counts = _lane_counts(ws, state)
        resolved = _resolved_count(ws, state)
        blocking = _blocking(ws, state)

        return render_template(
            "workspace.html",
            lane=lane,
            drafts=drafts,
            drafts_lane=DRAFTS_LANE,
            members=members,
            selected=selected,
            counts=counts,
            resolved=resolved,
            total=len(ws.candidates),
            blocking=blocking,
            handback=adapters.handback_note(ws),
            apparatus=_apparatus_context(ws, state, selected, members),
            lane_of=lambda c: _lane_of(state, c),
            **_common(run_id, ws, state),
        )

    @app.get("/run/<run_id>/_apparatus")
    def frag_apparatus(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        candidate = ws.get(request.args.get("rule") or "")
        if candidate is None:
            abort(404)
        reviewlog.append(run_id, "select", rule_id=candidate.rule_id)
        return render_template(
            "_partials/apparatus.html",
            run_id=run_id,
            apparatus=_apparatus_context(ws, state, candidate),
            state=state,
        )

    @app.post("/run/<run_id>/verdict")
    def verdict(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        rule_id = request.form.get("rule_id") or ""
        action = request.form.get("action") or ""
        lane = request.form.get("lane") or "NEEDS_JUDGMENT"
        candidate = _candidate_or_404(ws, rule_id)

        if action in ("keep", "reject", "unresolve"):
            reviewlog.append(
                run_id,
                action,
                rule_id=rule_id,
                rationale=request.form.get("rationale") or None,
                predicate_hash=reviewlog.predicate_hash(candidate.predicate),
            )
        elif action == "lane_move":
            to_lane = request.form.get("to") or ""
            if to_lane not in adapters.LANES:
                abort(400, "Unknown lane.")
            reviewlog.append(
                run_id,
                "lane_move",
                rule_id=rule_id,
                **{"from": _lane_of(state, candidate), "to": to_lane},
            )
            return redirect(url_for("workspace", run_id=run_id, lane=to_lane, rule=rule_id))
        else:
            abort(400, "Unknown action.")

        # Verdicts advance to the next unresolved candidate in the lane.
        state = reviewlog.reduce_state(run_id)
        members = _lane_members(ws, state, lane)
        nxt = _next_unresolved(members, state, rule_id) if action != "unresolve" else rule_id
        return redirect(url_for("workspace", run_id=run_id, lane=lane, rule=nxt or None))

    @app.post("/run/<run_id>/verdict/bulk")
    def bulk_verdict(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        lane = request.form.get("lane") or "NEEDS_JUDGMENT"
        action = request.form.get("action") or ""
        if lane not in adapters.LANES:
            abort(400, "Unknown lane.")
        if action not in ("keep", "reject"):
            abort(400, "Unknown bulk action.")

        members = _lane_members(ws, state, lane)
        for candidate in members:
            reviewlog.append(
                run_id,
                action,
                rule_id=candidate.rule_id,
                predicate_hash=reviewlog.predicate_hash(candidate.predicate),
            )
        return redirect(url_for("workspace", run_id=run_id, lane=lane))

    @app.post("/run/<run_id>/log")
    def log_read_event(run_id: str) -> ResponseReturnValue:
        """Beacon for read-only events. Logged for measurement, never reduced."""
        payload = request.get_json(silent=True) or {}
        action = str(payload.get("action") or "")
        if action not in reviewlog.READ_ACTIONS:
            abort(400, "Only read events may be logged this way.")
        reviewlog.append(
            run_id,
            action,
            rule_id=payload.get("rule_id"),
            step=payload.get("step"),
            kind=payload.get("kind"),
        )
        return ("", 204)

    @app.get("/run/<run_id>/inspect/<rule_id>")
    def inspection(run_id: str, rule_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        candidate = _candidate_or_404(ws, rule_id)
        lane = _lane_of(state, candidate)
        view = request.args.get("view") or "trace"
        if view not in ("trace", "field", "table", "columns", "data"):
            view = "trace"

        step_index = request.args.get("step", type=int) or (
            next(
                (s.index for s in candidate.audit if candidate.stability.is_split(s.index)),
                candidate.audit[0].index if candidate.audit else 1,
            )
        )
        step = next((s for s in candidate.audit if s.index == step_index), None)
        reviewlog.append(run_id, "open_inspection", rule_id=rule_id, step=step_index)

        node_kind = request.args.get("node") or (candidate.evidence[0].kind if candidate.evidence else "")

        # The dossier answers the reviewer's real question: what does the whole
        # pipeline know about the columns this rule constrains?
        dossiers = []
        if view == "columns":
            focus = request.args.get("column")
            wanted = [focus] if focus in candidate.columns else candidate.columns
            dossiers = [analytics.column_dossier(run_id, c) for c in wanted]

        # Read only for the view that shows it: the snapshot costs a query.
        snap = analytics.snapshot(run_id, highlight=candidate.columns) if view == "data" else None

        return render_template(
            "inspection.html",
            candidate=candidate,
            lane=lane,
            view=view,
            step=step,
            step_index=step_index,
            queue=_lane_members(ws, state, lane),
            counts=_lane_counts(ws, state),
            node_kind=node_kind,
            node=candidate.evidence_by_kind(node_kind),
            graph=_graph(candidate),
            dossiers=dossiers,
            snap=snap,
            focus_column=request.args.get("column") or "",
            **_common(run_id, ws, state),
        )

    @app.get("/run/<run_id>/_step")
    def frag_step(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        candidate = _candidate_or_404(ws, request.args.get("rule") or "")
        index = request.args.get("i", type=int) or 1
        step = next((s for s in candidate.audit if s.index == index), None)
        if step is None:
            abort(404)
        # (rule_id, step_index, timestamp): the RQ2 behavioural measure.
        reviewlog.append(run_id, "open_step", rule_id=candidate.rule_id, step=index)
        return render_template("_partials/step_detail.html", candidate=candidate, step=step)

    @app.get("/run/<run_id>/_node")
    def frag_node(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        candidate = _candidate_or_404(ws, request.args.get("rule") or "")
        kind = request.args.get("kind") or ""
        node = candidate.evidence_by_kind(kind)
        if node is None:
            abort(404)
        reviewlog.append(run_id, "open_node", rule_id=candidate.rule_id, kind=kind)
        return render_template("_partials/node_detail.html", run_id=run_id, candidate=candidate, node=node)

    def _after_author(run_id: str, rule_id: str) -> ResponseReturnValue:
        """Return to whichever surface the reviewer was authoring from.

        The session composer and the authoring pane post to the same endpoints, so
        an action means the same thing and lands in the same log either way.
        """
        if (request.form.get("redirect_to") or "") == "session":
            return redirect(url_for("session", run_id=run_id, rule=rule_id))
        return redirect(url_for("author", run_id=run_id, rule_id=rule_id))

    @app.get("/run/<run_id>/author/<rule_id>")
    def author(run_id: str, rule_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        # A reviewer-added rule lives only in the review log, so it is never in the
        # workspace — demanding a candidate would 404 the page the add flow lands on.
        candidate = None if rule_id == "new" else ws.get(rule_id)
        new = candidate is None
        if new and rule_id != "new" and state.draft_of(rule_id) is None:
            abort(404, f"No candidate {rule_id} in this run.")
        return render_template(
            "authoring.html",
            new=new,
            candidate=candidate,
            rule_id=rule_id,
            draft=state.draft_of(rule_id),
            preview=state.preview_of(rule_id),
            rule_state=state.rule_state(rule_id),
            diff=_diff_context(ws, state, rule_id, candidate),
            cautions=preview_mod.cautions(state.preview_of(rule_id)),
            preview_current=state.preview_is_current(rule_id),
            preview_unexecutable=state.preview_unexecutable(rule_id),
            approved=state.is_approved(rule_id),
            approved_unverified=state.approved_without_evidence(rule_id),
            tables=[ws.table_id] if ws.table_id else [],
            table_columns=authoring.columns_for(run_id, ws.table_id),
            **_common(run_id, ws, state),
        )

    @app.post("/run/<run_id>/author/<rule_id>/draft")
    def author_draft(run_id: str, rule_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        # "new" mints an id; an already-minted R-WEB-* rule keeps its own. Neither
        # has a candidate behind it, so neither may be looked up as one.
        mint = rule_id == "new"
        candidate = None if mint else ws.get(rule_id)
        if candidate is None and not mint and state.draft_of(rule_id) is None:
            abort(404, f"No candidate {rule_id} in this run.")
        req = (request.form.get("request") or "").strip()
        if not req:
            flash("Describe the change you intend before drafting.")
            return _after_author(run_id, rule_id)

        table = request.form.get("table") or (candidate.table if candidate else ws.table_id)
        columns = request.form.getlist("columns") or (candidate.columns if candidate else [])

        # Iterating in conversation ("now make it 50") has to build on the live
        # draft, not on the originally mined rule — otherwise every follow-up
        # silently discards the last one.
        live = state.draft_of(rule_id)
        if live is not None and live.predicate:
            base = {
                "rule_id": rule_id,
                "formal_predicate": live.predicate,
                "natural_language": live.natural_language,
                "columns": live.columns or (candidate.columns if candidate else []),
                "table": live.table or table,
                "rule_type": candidate.raw.get("rule_type") if candidate else "",
                "family": candidate.family if candidate else "",
            }
        elif candidate is None:
            base = None
        else:
            base = {
                "rule_id": candidate.rule_id,
                "formal_predicate": candidate.predicate,
                "natural_language": candidate.natural_language,
                "columns": candidate.columns,
                "table": candidate.table,
                "rule_type": candidate.raw.get("rule_type"),
                "family": candidate.family,
            }
        result = authoring.draft(run_id, req, rule=base, table=table, columns=list(columns))

        target = rule_id
        if mint:
            target = f"R-WEB-{len(state.additions) + 1:03d}"

        reviewlog.append(
            run_id,
            "draft",
            rule_id=target,
            request=req,
            natural_language=result.get("natural_language") or "",
            predicate=result.get("formal_predicate") or "",
            predicate_version=state.version_of(target) + 1,
            rationale=result.get("rationale") or "",
            added=mint or None,
            columns=list(result.get("columns") or columns),
            table=result.get("table") or table,
            source=result.get("source"),
            parse_failed=bool(result.get("parse_failed")) or None,
        )
        return _after_author(run_id, target)

    @app.post("/run/<run_id>/author/<rule_id>/edit")
    def author_edit(run_id: str, rule_id: str) -> ResponseReturnValue:
        from verity_web import structured

        state = reviewlog.reduce_state(run_id)
        draft = state.draft_of(rule_id)
        if draft is None:
            abort(400, "Nothing is being drafted for this candidate.")
        field = request.form.get("field") or ""
        value = request.form.get("value") or ""
        if field not in (
            "predicate",
            "natural_language",
            "columns",
            "scope",
            "operator",
            "threshold",
            "negation",
            "direction",
        ):
            abort(400, "Unknown field.")

        if field == "predicate":
            before, after = draft.predicate, value
        elif field == "natural_language":
            before, after = draft.natural_language, value
        else:
            # A structured-field edit is applied to the predicate, so the field the
            # reviewer sees and the form the engine runs can never diverge.
            before = draft.predicate
            after, error = structured.apply_field_edit(draft.predicate, field, value)
            if error:
                flash(error)
                return _after_author(run_id, rule_id)
            field = "predicate"

        if after == before:
            return _after_author(run_id, rule_id)

        # The edit invalidates the preview: the reducer clears it and bumps the
        # version, so approval must be earned against the new form.
        reviewlog.append(
            run_id,
            "edit_field",
            rule_id=rule_id,
            field=field,
            predicate_version=draft.version + 1,
            **{"from": before, "to": after},
        )
        return _after_author(run_id, rule_id)

    @app.post("/run/<run_id>/author/<rule_id>/preview")
    def author_preview(run_id: str, rule_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        candidate = ws.get(rule_id)
        draft = state.draft_of(rule_id)
        if candidate is None and draft is None:
            abort(404)
        rule = _rule_dict(ws, candidate, draft, rule_id)
        result = preview_mod.run_preview(run_id, rule)
        reviewlog.append(
            run_id,
            "preview",
            rule_id=rule_id,
            predicate_version=state.version_of(rule_id),
            predicate_hash=reviewlog.predicate_hash(rule["formal_predicate"]),
            **result,
        )
        return _after_author(run_id, rule_id)

    @app.post("/run/<run_id>/author/<rule_id>/approve")
    def author_approve(run_id: str, rule_id: str) -> ResponseReturnValue:
        state = reviewlog.reduce_state(run_id)
        # The gate, enforced server-side too. A preview must have been *attempted* on
        # this predicate version; if the engine could not run it, the reviewer may
        # still approve, and the log records that no evidence stands behind it.
        if not state.can_approve(rule_id):
            flash("Approval is unavailable until a preview has been executed on this predicate version.")
            return _after_author(run_id, rule_id)
        reviewlog.append(
            run_id,
            "approve_form",
            rule_id=rule_id,
            predicate_version=state.version_of(rule_id),
            unverified=True if state.preview_unexecutable(rule_id) else None,
        )
        reviewlog.append(run_id, "modify", rule_id=rule_id)
        if (request.form.get("redirect_to") or "") == "session":
            return redirect(url_for("session", run_id=run_id, rule=rule_id))
        return redirect(url_for("workspace", run_id=run_id, rule=rule_id))

    @app.post("/run/<run_id>/author/<rule_id>/discard")
    def author_discard(run_id: str, rule_id: str) -> ResponseReturnValue:
        reviewlog.append(run_id, "discard_draft", rule_id=rule_id)
        ws = _workspace_or_404(run_id)
        known = ws.get(rule_id) is not None
        back = request.form.get("redirect_to") or ""
        if back == "session":
            return redirect(url_for("session", run_id=run_id, rule=rule_id if known else None))
        if back == "drafts":
            return redirect(url_for("workspace", run_id=run_id, lane=DRAFTS_LANE))
        return redirect(url_for("workspace", run_id=run_id, rule=rule_id if known else None))

    @app.get("/run/<run_id>/seal")
    def seal_screen(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        rules = seal.assemble(ws, state)
        return render_template(
            "seal.html",
            rules=rules,
            counts=seal.counts(rules),
            blocking=_blocking(ws, state),
            manifest=seal.manifest(rules, state),
            rejected=sum(1 for c in ws.candidates if state.action_of(c.rule_id) == "reject"),
            versions=reviewlog.seal_versions(run_id),
            snapshot=preview_mod._snapshot_hash(config.RUNS_ROOT / run_id),
            confirm=request.args.get("confirm") == "1",
            reset_confirm=request.args.get("reset") == "1",
            n_decided=_resolved_count(ws, state),
            **_common(run_id, ws, state),
        )

    @app.post("/run/<run_id>/seal/confirm")
    def seal_confirm(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        blocking = _blocking(ws, state)
        if blocking:
            flash(f"Sealing is blocked: {len(blocking)} item(s) still need attention.")
            return redirect(url_for("seal_screen", run_id=run_id))
        try:
            version, n = seal.commit(run_id, ws, state)
        except Exception as exc:
            flash(f"Sealing failed: {exc}")
            return redirect(url_for("seal_screen", run_id=run_id))
        flash(f"Sealed {n} rule(s) as version {version}. The workspace is now read-only.")
        return redirect(url_for("seal_screen", run_id=run_id))

    @app.post("/run/<run_id>/seal/reopen")
    def seal_reopen(run_id: str) -> ResponseReturnValue:
        seal.reopen(run_id)
        flash("Reopened as a new version. The prior seal is kept in the version history.")
        return redirect(url_for("workspace", run_id=run_id))

    @app.post("/run/<run_id>/seal/reset")
    def seal_reset(run_id: str) -> ResponseReturnValue:
        """Discard the whole review and start again from the mined lanes."""
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        # Two clicks, like sealing. This throws away work that cannot be recovered
        # from the interface, so it is never one mis-aimed press away.
        if request.form.get("confirm") != "1":
            flash("Starting the review again discards every verdict and draft. Confirm on the seal screen.")
            return redirect(url_for("seal_screen", run_id=run_id, reset=1))
        n = sum(1 for c in ws.candidates if state.resolved(c.rule_id))
        seal.reset(run_id)
        flash(
            f"Review restarted: {n} verdict(s) and {len(state.drafts)} draft(s) discarded. "
            f"Sealed versions are kept in the version history."
        )
        return redirect(url_for("workspace", run_id=run_id, lane="NEEDS_JUDGMENT"))

    @app.get("/run/<run_id>/seal/diff/<int:version>")
    def seal_diff(run_id: str, version: int) -> ResponseReturnValue:
        versions = {int(v.get("version") or 0): v for v in reviewlog.seal_versions(run_id)}
        newer = max(versions) if versions else 0
        if version not in versions or newer not in versions:
            abort(404)
        return jsonify(reviewlog.diff_versions(versions[version], versions[newer]))

    @app.post("/run/<run_id>/session/clear")
    def session_clear(run_id: str) -> ResponseReturnValue:
        """Start the transcript again. Verdicts, drafts, and previews are untouched."""
        _workspace_or_404(run_id)
        reviewlog.append(run_id, "clear_session")
        return redirect(url_for("session", run_id=run_id))

    @app.get("/run/<run_id>/session")
    def session(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        requested = request.args.get("rule") or ""

        # Attach a rule only when the reviewer asked for one, so a conversation never
        # starts about whatever rule the ledger happened to be showing.
        candidate = None if requested == "new" else ws.get(requested)
        new = candidate is None

        # A reviewer-added rule lives only in the log, so its draft id is the focus.
        if candidate is not None:
            draft_rule_id = candidate.rule_id
        elif requested and requested != "new":
            draft_rule_id = requested
        else:
            draft_rule_id = "new"
            if requested == "new" and state.additions:
                # Continue the latest addition while it is unapproved, rather than starting another.
                latest = state.additions[-1]
                if not state.is_approved(latest):
                    draft_rule_id = latest

        draft = state.draft_of(draft_rule_id)
        focus = candidate.rule_id if candidate else draft_rule_id
        rules = seal.assemble(ws, state)

        # The picker: everything the reviewer could talk about, grouped so a rule is
        # findable by name rather than by remembering which lane it sits in.
        pickable = [
            {"rule_id": c.rule_id, "label": c.short_nl, "group": adapters.LANE_LABEL[_lane_of(state, c)]}
            for c in ws.candidates
        ] + [
            {"rule_id": r, "label": (state.drafts[r].natural_language or r), "group": "Your drafts"}
            for r in state.additions
            if r in state.drafts
        ]

        return render_template(
            "session.html",
            turns=session_mod.build(run_id, ws, state, focus=focus),
            chips=session_mod.reply_chips(candidate, state),
            suggestions=session_mod.prompt_suggestions(candidate),
            candidate=candidate,
            new=new,
            pickable=pickable,
            pick_groups=sorted({p["group"] for p in pickable}),
            focus_id=focus if (candidate or draft) else "",
            draft_rule_id=draft_rule_id,
            lane=_lane_of(state, candidate) if candidate else "",
            draft=draft,
            diff=_diff_context(ws, state, draft_rule_id, candidate),
            preview=state.preview_of(draft_rule_id),
            rule_state=state.rule_state(draft_rule_id),
            preview_current=state.preview_is_current(draft_rule_id),
            preview_unexecutable=state.preview_unexecutable(draft_rule_id),
            approved=state.is_approved(draft_rule_id),
            approved_unverified=state.approved_without_evidence(draft_rule_id),
            cautions=preview_mod.cautions(state.preview_of(draft_rule_id)),
            counts=seal.counts(rules),
            n_sealable=len(rules),
            blocking=_blocking(ws, state),
            **_common(run_id, ws, state),
        )

    @app.get("/run/<run_id>/bench")
    def bench(run_id: str) -> ResponseReturnValue:
        ws = _workspace_or_404(run_id)
        state = reviewlog.reduce_state(run_id)
        lane = _resume_lane(state, ws, request.args.get("lane"))
        members = _lane_members(ws, state, lane)
        if not members:
            return redirect(url_for("workspace", run_id=run_id, lane=lane))
        selected_id = _selection(members, request.args.get("rule"), state)
        index = next((i for i, c in enumerate(members) if c.rule_id == selected_id), 0)
        candidate = members[index]
        return render_template(
            "bench.html",
            lane=lane,
            members=members,
            candidate=candidate,
            index=index,
            preview=state.preview_of(candidate.rule_id),
            resolved=_resolved_count(ws, state),
            blocking=_blocking(ws, state),
            peek=members[index + 1 : index + 4],
            **_common(run_id, ws, state),
        )

    @app.errorhandler(404)
    def not_found(error: HTTPException) -> ResponseReturnValue:
        return render_template("error.html", code=404, message=str(error)), 404

    @app.errorhandler(400)
    def bad_request(error: HTTPException) -> ResponseReturnValue:
        return render_template("error.html", code=400, message=str(error)), 400


def _rule_dict(
    ws: adapters.Workspace, candidate: adapters.Candidate | None, draft: reviewlog.Draft | None, rule_id: str
) -> dict:
    if candidate is not None:
        return authoring.rule_for_preview(candidate, draft)
    return {
        "rule_id": rule_id,
        "table": (draft.table if draft else "") or ws.table_id,
        "columns": list(draft.columns) if draft else [],
        "rule_type": "SOFT_EXPECTATION",
        "formal_predicate": draft.predicate if draft else "",
        "natural_language": draft.natural_language if draft else "",
    }


def _diff_context(
    ws: adapters.Workspace, state: reviewlog.ReviewState, rule_id: str, candidate: adapters.Candidate | None
) -> dict | None:
    """The NL diff and the editable five-field diff for a live draft."""
    from verity_web import structured

    draft = state.draft_of(rule_id)
    if draft is None:
        return None
    old_nl = candidate.natural_language if candidate else ""
    old_html, new_html = authoring.nl_diff(old_nl, draft.natural_language)
    before = candidate.form if candidate else structured.StructuredForm()
    # Always derived from the predicate, never from what was typed into a field:
    # the predicate is the executable form, so it is also the displayed truth.
    after = structured.parse_predicate_only(draft.predicate, base=before)
    # `parse_predicate_only` carries columns over from the mined signal, which is
    # right for a threshold tweak and wrong once the draft names other columns
    # entirely — the pack would then ship a rule whose columns its own predicate
    # never mentions. The draft's own columns win when it has them.
    if draft.columns:
        after.columns = ", ".join(draft.columns)
    return {
        "old_html": old_html,
        "new_html": new_html,
        "rows": authoring.structured_diff(before, after),
        "old_predicate": candidate.predicate if candidate else "",
    }


#: The graph's coordinate space. SVG units map 1:1 to px, because the node labels
#: are absolutely positioned HTML over the SVG — interpolation into an SVG <text>
#: element silently fails to render.
GRAPH_W, GRAPH_H = 860, 600
GRAPH_R = 76
#: Must match `.node-label { width }` in the stylesheet — the labels are HTML, so
#: their width is the one graph dimension CSS owns rather than this module.
LABEL_W = 150


def _graph(candidate: adapters.Candidate) -> dict:
    """Node and edge geometry for the provenance field.

    A radial layout, not a fixed drawing. Only the stance encoding — line style
    and width — carries meaning; the positions are just a legible arrangement.
    """
    import math

    cx, cy = GRAPH_W // 2, GRAPH_H // 2
    radius = {"supports": 3.5, "supports_weakly": 1.5, "objects": 2.0, "stale": 1.0}
    dash = {"objects": "6 5", "stale": "6 5"}
    colour = {"supports": "#2E6F82", "supports_weakly": "#2E6F82", "objects": "#A8741E", "stale": "#B4AFA4"}

    nodes, edges = [], []
    n = len(candidate.evidence) or 1
    for i, ref in enumerate(candidate.evidence):
        angle = -math.pi / 2 + (2 * math.pi * i / n)
        distance = 190
        r = 34 if ref.stance in ("supports", "objects") else 26
        cos, sin = math.cos(angle), math.sin(angle)
        x, y = cx + distance * cos, cy + distance * sin

        # Anchor each label to the side of its node it sits on, rather than
        # centring one block on a point — a centred block overlaps the circle for
        # any node that is not directly above or below the centre.
        if abs(cos) > 0.5:
            align = "left" if cos > 0 else "right"
            label_x, label_y = x + (r + 13) * (1 if cos > 0 else -1), y
        else:
            align = "below" if sin > 0 else "above"
            label_x, label_y = x, y + (r + 13) * (1 if sin > 0 else -1)

        nodes.append(
            {
                "kind": ref.kind,
                "title": ref.title,
                "sub": _node_sub(candidate, ref),
                "x": round(x, 1),
                "y": round(y, 1),
                "r": r,
                "stroke": colour.get(ref.stance, "#8B8780"),
                "label_x": round(label_x, 1),
                "label_y": round(label_y, 1),
                "align": align,
                "stance": ref.stance,
            }
        )
        edges.append(
            {
                "kind": ref.kind,
                "x1": cx,
                "y1": cy,
                "x2": round(x, 1),
                "y2": round(y, 1),
                "stroke": colour.get(ref.stance, "#8B8780"),
                "width": radius.get(ref.stance, 1.5),
                "dash": dash.get(ref.stance, ""),
            }
        )
    # The labels are HTML boxes anchored beside their node, so they reach past the
    # SVG's own width. The screen has to scale the graph and its labels as one
    # thing, which means knowing how wide that thing really is.
    extents = [0.0, float(GRAPH_W)]
    for node in nodes:
        left = {
            "right": node["label_x"] - LABEL_W,
            "above": node["label_x"] - LABEL_W / 2,
            "below": node["label_x"] - LABEL_W / 2,
        }.get(node["align"], node["label_x"])
        extents += [left, left + LABEL_W]

    return {
        "cx": cx,
        "cy": cy,
        "r": GRAPH_R,
        "w": GRAPH_W,
        "h": GRAPH_H,
        "content_w": round(max(extents) - min(min(extents), 0.0)),
        "nodes": nodes,
        "edges": edges,
    }


def _node_sub(candidate: adapters.Candidate, ref: adapters.EvidenceRef) -> str:
    """The drafts node carries the count, where it describes the drafts.

    Confidence is decomposed rather than displayed: "1 of 2 drafts agree" belongs
    on the drafts node, not beside the rule where it would look like a property of
    the rule.
    """
    if ref.kind == "drafts":
        return candidate.stability.label
    if ref.facts:
        return f"{ref.facts[0].key} {ref.facts[0].value}"
    return ref.stance.replace("_", " ")


app = create_app()
