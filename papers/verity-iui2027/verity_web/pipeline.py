# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Driving stages 0 to 8.

Every stage here is a thin call to a ``verity_builder`` library entry point, so
artefact bytes are identical for identical inputs.

Long stages are submitted through ``verity_web.bg_task``: daemon threads that
write status and log files into the run directory. The stage strip polls those
files, so a stage can run for minutes while the rest of the interface stays
usable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_web import bg_task, config, stages
from verity_web.repo import get_repo

if TYPE_CHECKING:
    from verity_builder.profiling.structural import ProfileMode

#: Stages the interface can start. Stage 0 is the upload form; stage 8 is a download.
RUNNABLE = ("stage1", "stage2", "stage3", "stage4", "stage_l2", "stage_human_review", "stage_execute")

_STAGE1_CONFIG_FILE = ".stage1_config.json"
_L2_CONFIG_FILE = ".l2_config.json"
_L2_LIVE_FILE = ".stage_l2_live.json"

_L2_STEP_NUMS = {
    "signals": 1,
    "domain": 2,
    "sampling": 3,
    "packing": 4,
    "self_consistency": 5,
    "dpp": 6,
    "typing": 7,
    "streams": 8,
}

_L2_STEP_LABELS = {
    "signals": "Signal collection",
    "domain": "Domain inference",
    "sampling": "Stratified sampling",
    "packing": "Context packing",
    "self_consistency": "Tab-CoT reasoning",
    "dpp": "DPP de-duplication",
    "typing": "Typing and ranking",
    "streams": "Stream regeneration",
}

_L2_TOTAL_STEPS = 8


def load_stage1_config(run_id: str) -> dict:
    """Load Stage 1 / Level 1 profiling configuration from disk."""
    run_dir = config.RUNS_ROOT / run_id
    config_path = run_dir / _STAGE1_CONFIG_FILE
    if not config_path.exists():
        return _stage1_config_defaults()
    try:
        saved = json.loads(config_path.read_text())
    except Exception:
        return _stage1_config_defaults()
    if not isinstance(saved, dict):
        return _stage1_config_defaults()
    defaults = _stage1_config_defaults()
    defaults.update({k: v for k, v in saved.items() if v is not None})
    return defaults


def save_stage1_config(run_id: str, stage1_config: dict) -> None:
    """Save Stage 1 / Level 1 profiling configuration to disk."""
    run_dir = config.RUNS_ROOT / run_id
    config_path = run_dir / _STAGE1_CONFIG_FILE
    config_path.write_text(json.dumps(stage1_config, indent=2))


def load_l2_config(run_id: str) -> dict:
    """Load L2 configuration from disk, or return defaults."""
    run_dir = config.RUNS_ROOT / run_id
    config_path = run_dir / _L2_CONFIG_FILE
    if not config_path.exists():
        return _l2_config_defaults()
    try:
        saved = json.loads(config_path.read_text())
    except Exception:
        return _l2_config_defaults()
    if not isinstance(saved, dict):
        return _l2_config_defaults()
    defaults = _l2_config_defaults()
    defaults.update({k: v for k, v in saved.items() if v is not None})
    return defaults


def save_l2_config(run_id: str, l2_config: dict) -> None:
    """Save L2 configuration to disk."""
    run_dir = config.RUNS_ROOT / run_id
    config_path = run_dir / _L2_CONFIG_FILE
    config_path.write_text(json.dumps(l2_config, indent=2))


def _stage1_config_defaults() -> dict:
    """Default Stage 1 / Level 1 configuration values."""
    from verity_builder.profiling.level1.schemas import ALL_FAMILIES, Level1Config
    from verity_builder.profiling.relationship import _PROFILE_MAX_ROWS

    defaults = Level1Config()
    return {
        "afd_epsilon": defaults.afd_epsilon,
        "pfd_per_value_min": defaults.pfd_per_value_min,
        "support_min": defaults.support_min,
        "tale_top_k": defaults.tale_top_k,
        "dc_g1_max": defaults.dc_g1_max,
        "enabled_families": sorted(ALL_FAMILIES),
        "threads": 0 if defaults.threads is None else int(defaults.threads),
        "profile_max_rows": _PROFILE_MAX_ROWS,
    }


def _l2_config_defaults() -> dict:
    """Default L2 configuration values from the engine config."""
    from verity_builder.level2.schemas import Level2Config

    defaults = Level2Config()
    settings = config.llm_settings()
    return {
        "oracle_model": settings.get("model") or defaults.oracle_model,
        "temperature": defaults.temperature,
        "max_workers": int(settings.get("max_workers") or 8),
        "domain_override": "",
        "data_notes": "",
        "n_self_consistency": defaults.n_self_consistency,
        "batch_size": defaults.batch_size,
        "max_signals": defaults.max_signals,
        "token_budget_per_bundle": defaults.token_budget_per_bundle,
        "oracle_max_tokens": defaults.oracle_max_tokens,
        "sample_modal": defaults.sample_modal,
        "sample_residual": defaults.sample_residual,
        "sample_boundary": defaults.sample_boundary,
        "conf_hard": defaults.conf_hard,
        "conf_soft_low": defaults.conf_soft_low,
        "conf_anomaly": defaults.conf_anomaly,
        "interest_conjecture": defaults.interest_conjecture,
        "alpha": defaults.alpha,
        "beta": defaults.beta,
        "time_budget_s": defaults.time_budget_s,
    }


def _log(run_dir: Path, stage_id: str, message: str) -> None:
    bg_task.log_write(run_dir, stage_id, message)


def _write_l2_live(run_dir: Path, event: dict) -> None:
    """Persist the latest rich L2 progress snapshot for the polling UI."""
    stage = str(event.get("stage") or "")
    phase = str(event.get("phase") or "")
    step_num = _L2_STEP_NUMS.get(stage, 0)
    step_label = _L2_STEP_LABELS.get(stage, stage or "Working")
    step_fraction = None
    step_text = ""
    if step_num > 0:
        if phase == "start":
            step_fraction = (step_num - 1) / _L2_TOTAL_STEPS
            step_text = f"Step {step_num} of {_L2_TOTAL_STEPS} - {step_label}"
        elif phase in ("end", "budget_exceeded"):
            step_fraction = step_num / _L2_TOTAL_STEPS
            step_text = f"Step {step_num} of {_L2_TOTAL_STEPS} - {step_label} complete"
        else:
            step_fraction = max(0.0, (step_num - 1) / _L2_TOTAL_STEPS)
            step_text = f"Step {step_num} of {_L2_TOTAL_STEPS} - {step_label}"

    detail_fraction = None
    detail_done = 0
    detail_total = 0
    detail_text = ""
    detail_kind = ""

    if stage == "sampling" and phase == "progress":
        table = str(event.get("table") or "").strip()
        if event.get("loading"):
            rows_total = int(event.get("rows_total", 0) or 0)
            rows_read = int(event.get("rows_read", 0) or 0)
            if rows_total > 0:
                detail_fraction = min(rows_read / rows_total, 1.0)
                detail_text = f"Loading table '{table}' - {rows_read:,} of {rows_total:,} rows"
                detail_done, detail_total = rows_read, rows_total
            else:
                detail_fraction = 0.0
                detail_text = f"Loading table '{table}' into memory"
            detail_kind = "rows"
        else:
            detail_done = int(event.get("done", 0) or 0)
            detail_total = max(int(event.get("total", 1) or 1), 1)
            detail_fraction = min(detail_done / detail_total, 1.0)
            detail_text = f"Sampling {detail_done} of {detail_total} signals"
            if table:
                detail_text += f" - table '{table}'"
            detail_kind = "signals"

    elif stage == "self_consistency":
        if phase == "start":
            n_bundles = int(event.get("n_bundles", 0) or 0)
            n_runs = int(event.get("n_runs", 0) or 0)
            workers = int(event.get("workers", 1) or 1)
            detail_total = max(n_bundles, 0)
            detail_text = f"Starting Tab-CoT on {n_bundles} bundles x N={n_runs} runs" + (
                f" with {workers} workers" if workers > 1 else ""
            )
            detail_kind = "bundles"
        elif phase == "progress":
            detail_done = int(event.get("done", 0) or 0)
            detail_total = max(int(event.get("total", 1) or 1), 1)
            detail_fraction = min(detail_done / detail_total, 1.0)
            source = str(event.get("source") or "").strip()
            signal_type = str(event.get("signal_type") or "").strip()
            confidence = event.get("confidence")
            conf_text = f"{float(confidence):.2f}" if isinstance(confidence, (int, float)) else "-"
            columns = [str(c).strip() for c in (event.get("columns") or []) if str(c).strip()]
            cols_text = f" on {', '.join(columns[:3])}" if columns else ""
            detail_text = (
                f"Bundle {detail_done} of {detail_total} - latest: {source} {signal_type}{cols_text}"
                f" - confidence {conf_text}"
            ).strip()
            detail_kind = "bundles"
        elif phase == "skipped":
            detail_text = f"Skipped {event.get('bundle_id') or 'bundle'} - {event.get('reason') or 'no reason given'}"
            detail_kind = "bundles"
        elif phase == "budget_exceeded":
            detail_done = int(event.get("done", 0) or 0)
            detail_total = max(int(event.get("total", 1) or 1), 1)
            detail_fraction = min(detail_done / detail_total, 1.0)
            detail_text = f"Time budget reached after {detail_done} of {detail_total} bundles"
            detail_kind = "bundles"
        elif phase == "end":
            n_candidates = int(event.get("n_candidates", 0) or 0)
            detail_text = f"Tab-CoT complete - produced {n_candidates} candidate rules"
            detail_kind = "bundles"

    snapshot = {
        "stage": stage,
        "phase": phase,
        "step_num": step_num,
        "step_total": _L2_TOTAL_STEPS,
        "step_label": step_label,
        "step_fraction": step_fraction,
        "step_text": step_text,
        "detail_kind": detail_kind,
        "detail_fraction": detail_fraction,
        "detail_done": detail_done,
        "detail_total": detail_total,
        "detail_text": detail_text,
    }
    try:
        (run_dir / _L2_LIVE_FILE).write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))
    except Exception:
        pass


# Stage 1 — profiling


def _stage1(run_id: str, run_dir: Path, seed: int) -> str:
    from verity_builder.profiling.distributional import DistributionalProfiler
    from verity_builder.profiling.level1.schemas import ALL_FAMILIES, Level1Config
    from verity_builder.profiling.relationship import RelationshipProfiler
    from verity_builder.profiling.semantic_type import SemanticTypeInferrer
    from verity_builder.profiling.structural import StructuralProfiler
    from verity_builder.profiling.temporal import TemporalProfiler

    repo = get_repo()
    mode = _profile_mode(run_dir)

    pack_path = run_dir / "01_profiling_pack.json"
    if pack_path.exists():
        pack_path.unlink()

    _log(run_dir, "stage1", "structural profiling · columns and types")
    StructuralProfiler(repo=repo, mode=mode, seed=seed).profile_run(run_id)

    _log(run_dir, "stage1", "distributional profiling · value distributions")
    DistributionalProfiler(repo=repo, mode=mode, seed=seed).profile_run(run_id)

    _log(run_dir, "stage1", "temporal profiling · date and ordering patterns")
    TemporalProfiler(repo=repo, seed=seed).profile_run(run_id)

    def progress(message: str) -> None:
        _log(run_dir, "stage1", f"mining dependencies · {message}")

    stage1_cfg = load_stage1_config(run_id)
    enabled = {
        str(f).upper()
        for f in (stage1_cfg.get("enabled_families") or sorted(ALL_FAMILIES))
        if str(f).upper() in ALL_FAMILIES
    } or set(ALL_FAMILIES)
    threads = int(stage1_cfg.get("threads", 0) or 0)
    level1_config = Level1Config(
        afd_epsilon=float(stage1_cfg.get("afd_epsilon", 0.03)),
        tale_top_k=int(stage1_cfg.get("tale_top_k", 50)),
        pfd_per_value_min=float(stage1_cfg.get("pfd_per_value_min", 0.95)),
        dc_g1_max=float(stage1_cfg.get("dc_g1_max", 0.03)),
        support_min=float(stage1_cfg.get("support_min", 0.98)),
        threads=threads if threads > 0 else None,
        enabled_families=enabled,
    )
    profile_max_rows = int(stage1_cfg.get("profile_max_rows", 50_000) or 0)

    _log(run_dir, "stage1", "relationship profiling · mining dependencies")
    RelationshipProfiler(
        repo=repo,
        seed=seed,
        level1_config=level1_config,
        profile_max_rows=profile_max_rows,
    ).profile_run(run_id, progress_cb=progress)

    _log(run_dir, "stage1", "semantic types · inferring column meaning")
    inferrer = SemanticTypeInferrer(repo=repo, seed=seed)
    inferrer.infer_run(run_id)
    final_hash = inferrer.seal_run(run_id)

    return f"Profiling pack sealed ({str(final_hash)[:12]})."


def _profile_mode(run_dir: Path) -> ProfileMode:
    """In-memory or DuckDB, from the size gate the ingest report recorded."""
    from verity_builder.profiling.structural import ProfileMode
    from verity_web.repo import read_json

    report = read_json(run_dir / "00_ingest_report.json", default={}) or {}
    mode = (report.get("gate_results") or {}).get("maximum_size_mode")
    return ProfileMode.OOM if mode == "duckdb" else ProfileMode.IN_MEMORY


# Stages 2 to 4 — masking, roles, L0 rules


def _stage2(run_id: str, run_dir: Path, seed: int) -> str:
    from verity_builder.masking import PreExistingIssuesMasker

    _log(run_dir, "stage2", "detector ensemble · voting on pre-existing issues")
    summary = PreExistingIssuesMasker(repo=get_repo(), seed=seed).run(run_id)
    n = sum(
        (summary.get("per_table") or {}).get(t, {}).get("n_masked_cells", 0) for t in (summary.get("per_table") or {})
    )
    return f"Data health complete ({n} masked cell(s))."


def _stage3(run_id: str, run_dir: Path, seed: int) -> str:
    from verity_builder.roles import ColumnRoleClassifier

    _log(run_dir, "stage3", "classifying column roles")
    manifest = ColumnRoleClassifier(repo=get_repo(), seed=seed).run(run_id)
    tables = manifest.get("tables") or {}
    n = sum(len(table.get("columns") or {}) for table in tables.values())
    return f"Column roles assigned ({n} column(s))."


def _stage4(run_id: str, run_dir: Path, seed: int) -> str:
    from verity_builder.rules.catalog import build_catalog

    _log(run_dir, "stage4", "synthesising foundational (L0) rules")
    catalog = build_catalog(run_dir, seed)
    path = run_dir / "04_rule_catalog_L0.json"
    try:
        get_repo().put(
            run_id=run_id,
            stage="stage4",
            name="rule_catalog_L0",
            payload=path.read_bytes(),
            schema_version="rule_catalog_L0/1.0",
        )
    except Exception:
        pass  # already tracked; the file on disk is the contract
    return f"L0 catalogue built ({len(catalog.get('rules') or [])} rule(s))."


# Stage 5 — contextual rule mining (L2)

_L2_PHASES = {
    "domain": "inferring the dataset domain",
    "signals": "collecting symbolic signals",
    "bundles": "packing context bundles",
    "tabcot": "running the 8-step audit",
    "consistency": "measuring draft agreement",
    "scoring": "scoring and ranking",
    "streams": "writing documentation streams",
}


def _stage_l2(run_id: str, run_dir: Path, seed: int) -> str:
    from verity_builder.level2.runner import ProductionLLMAdapter, run_level2_synthesis
    from verity_builder.level2.schemas import Level2Config
    from verity_builder.llm.client import LLMClient

    settings = config.llm_settings()
    if not settings["api_key"]:
        raise RuntimeError("Contextual rule mining needs an oracle API key. Set VERITY_LLM_API_KEY.")

    l2_cfg = load_l2_config(run_id)
    oracle_model = str(l2_cfg.get("oracle_model") or settings["model"]).strip() or settings["model"]
    cfg = Level2Config(
        oracle_model=oracle_model,
        temperature=float(l2_cfg.get("temperature", settings["temperature"])),
        n_self_consistency=int(l2_cfg.get("n_self_consistency", 15)),
        batch_size=int(l2_cfg.get("batch_size", 4)),
        max_signals=int(l2_cfg.get("max_signals", 200)),
        token_budget_per_bundle=int(l2_cfg.get("token_budget_per_bundle", 2048)),
        sample_modal=int(l2_cfg.get("sample_modal", 3)),
        sample_residual=int(l2_cfg.get("sample_residual", 2)),
        sample_boundary=int(l2_cfg.get("sample_boundary", 2)),
        conf_hard=float(l2_cfg.get("conf_hard", 0.9)),
        conf_soft_low=float(l2_cfg.get("conf_soft_low", 0.7)),
        conf_anomaly=float(l2_cfg.get("conf_anomaly", 0.5)),
        interest_conjecture=float(l2_cfg.get("interest_conjecture", 0.5)),
        alpha=float(l2_cfg.get("alpha", 0.6)),
        beta=float(l2_cfg.get("beta", 0.4)),
        max_workers=max(1, int(l2_cfg.get("max_workers", settings["max_workers"]))),
        time_budget_s=int(l2_cfg.get("time_budget_s", 0)),
        oracle_max_tokens=int(l2_cfg.get("oracle_max_tokens", 16_384)),
    )

    def on_event(event: dict) -> None:
        _write_l2_live(run_dir, event)
        stage = str(event.get("stage") or event.get("phase") or "")
        label = _L2_PHASES.get(stage, stage or "working")
        done, total = event.get("done"), event.get("total")
        if done is not None and total:
            _log(run_dir, "stage_l2", f"{label} · {done} of {total}")
        else:
            _log(run_dir, "stage_l2", label)

    domain_override = l2_cfg.get("domain_override", "").strip() or None
    human_notes = l2_cfg.get("data_notes", "").strip() or None

    try:
        client = LLMClient(
            base_url=settings["endpoint"],
            api_key=settings["api_key"],
            model=oracle_model,
        )
    except Exception as exc:
        raise RuntimeError(f"Could not initialise the LLM client: {exc}") from exc
    llm = ProductionLLMAdapter(client, default_temperature=cfg.temperature)

    result, error_tb = run_level2_synthesis(
        run_dir,
        seed=seed,
        version=PIPELINE_VERSION,
        config=cfg,
        llm=llm,
        repo=get_repo(),
        on_event=on_event,
        domain_override=domain_override,
        human_notes=human_notes,
    )
    if error_tb:
        raise RuntimeError(error_tb)
    n = len(((result or {}).get("tiers") or {}).get("HARD_CONSTRAINT") or [])
    return f"Contextual mining complete ({n} hard, plus soft and conjectured rules)."


# Stage 6 — build the candidate list the workspace reads


def _stage_review(run_id: str, run_dir: Path, seed: int) -> str:
    """Assemble the review list from the stored Step-9 consensus.

    In the shipped ``merged`` review mode this makes **no oracle calls** — it reads
    the drafts already on disk — so the candidate list can be (re)built offline.
    """
    import json

    from verity_builder.level2 import review as l2review
    from verity_builder.level2.schemas import (
        ARTEFACT_CONTEXT_BUNDLES,
        ARTEFACT_L2_HUMAN_REVIEW,
        ARTEFACT_RULE_CATALOG_L2,
        ARTEFACT_RULE_CATALOG_L2_CONJECTURED,
        Level2Config,
    )
    from verity_web.repo import read_json

    primary = read_json(run_dir / ARTEFACT_RULE_CATALOG_L2, default={}) or {}
    conjectured = read_json(run_dir / ARTEFACT_RULE_CATALOG_L2_CONJECTURED, default={}) or {}
    tiers = primary.get("tiers") or {}
    rules = []
    for tier in ("HARD_CONSTRAINT", "SOFT_EXPECTATION", "DOMAIN_ANOMALY_FLAG"):
        rules.extend(dict(r) for r in (tiers.get(tier) or []))
    rules.extend(dict(r) for r in (conjectured.get("rules") or []))
    if not rules:
        raise RuntimeError("No mined rules found — run contextual rule mining first.")

    bundles_doc = read_json(run_dir / ARTEFACT_CONTEXT_BUNDLES, default={}) or {}
    bundles_by_id = {str(b.get("bundle_id")): b for b in (bundles_doc.get("bundles") or [])}

    runs_by_rule = {}
    for rule in rules:
        ref = str(rule.get("tab_cot_reasoning_ref") or "")
        record = read_json(run_dir / ref, default={}) if ref else {}
        parsed = []
        for key in sorted((record or {}), key=lambda k: int(k) if str(k).isdigit() else 0):
            payload = dict(((record or {}).get(key) or {}).get("parsed") or {})
            if not payload.get("parsing_failure") and payload.get("rows"):
                parsed.append(payload)
        runs_by_rule[str(rule.get("rule_id"))] = parsed

    cfg = Level2Config(oracle_model=config.llm_settings()["model"])

    def on_progress(done: int, total: int, rule_id: str) -> None:
        _log(run_dir, "stage_human_review", f"assembling candidates · {done} of {total} · {rule_id}")

    # No model is passed: assembling the review list makes no model calls.
    entries = l2review.build_review_list(rules, runs_by_rule, bundles_by_id, None, cfg, on_progress=on_progress)  # pyright: ignore[reportArgumentType]
    doc = {
        "schema_version": "l2_human_review/1.0",
        "pipeline_version": PIPELINE_VERSION,
        "generated_by": cfg.oracle_model,
        "n_rules": len(entries),
        "n_flagged": sum(1 for e in entries if e.get("review_status") == "flagged"),
        "n_corrected": sum(1 for e in entries if e.get("corrected")),
        "rules": entries,
    }
    path = run_dir / ARTEFACT_L2_HUMAN_REVIEW
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    try:
        get_repo().put(
            run_id, "stage_l2", ARTEFACT_L2_HUMAN_REVIEW, path.read_bytes(), schema_version="l2_human_review/1.0"
        )
    except Exception:
        try:
            repo = get_repo()
            repo.delete_artifact(run_id, "stage_l2", ARTEFACT_L2_HUMAN_REVIEW)
            repo.put(
                run_id, "stage_l2", ARTEFACT_L2_HUMAN_REVIEW, path.read_bytes(), schema_version="l2_human_review/1.0"
            )
        except Exception:
            pass
    return f"Candidate list assembled ({len(entries)} candidate(s), zero oracle calls)."


# Stage 7 — execute the sealed pack


def _stage_execute(run_id: str, run_dir: Path, seed: int) -> str:
    from verity_builder.execution.engine import run_and_save
    from verity_builder.execution.schemas import ARTEFACT_VIOLATION_REPORT

    _log(run_dir, "stage_execute", "running sealed rules against the snapshot")
    report = run_and_save(run_dir, seed)
    try:
        get_repo().put(
            run_id,
            "stage_execute",
            ARTEFACT_VIOLATION_REPORT,
            (run_dir / ARTEFACT_VIOLATION_REPORT).read_bytes(),
            schema_version="violation_report/1.0",
        )
    except Exception:
        pass
    return f"Executed {report.n_rules} rule(s); {report.total_violations} violation(s) found."


_RUNNERS = {
    "stage1": _stage1,
    "stage2": _stage2,
    "stage3": _stage3,
    "stage4": _stage4,
    "stage_l2": _stage_l2,
    "stage_human_review": _stage_review,
    "stage_execute": _stage_execute,
}


def start(run_id: str, stage_id: str, seed: int | None = None) -> str | None:
    """Submit a stage in the background. Returns an error string, or None."""
    if stage_id not in _RUNNERS:
        return f"Stage {stage_id} cannot be started from here."
    run_dir = config.RUNS_ROOT / run_id
    if not run_dir.exists():
        return "This run has no artefacts on disk yet."
    if bg_task.is_running(run_dir, stage_id):
        return None  # already running; the strip will show it

    seed = config.DEFAULT_SEED if seed is None else int(seed)
    runner = _RUNNERS[stage_id]
    bg_task.clear(run_dir, stage_id)
    if stage_id == "stage_l2":
        try:
            (run_dir / _L2_LIVE_FILE).unlink()
        except FileNotFoundError:
            pass

    def job() -> str:
        return runner(run_id, run_dir, seed)

    bg_task.submit(run_dir, stage_id, job)
    return None


def can_start(run_id: str, stage_id: str) -> tuple[bool, str]:
    """Whether a stage's inputs exist, and why not if they do not."""
    state = {s.stage_id: s for s in stages.stage_states(run_id)}
    upstream = stages._UPSTREAM.get(stage_id)
    if stage_id not in _RUNNERS:
        return False, "not startable from this interface"
    if upstream and state.get(upstream) and state[upstream].state != stages.SEALED:
        return False, f"needs {stages.STAGE_TITLES[upstream].lower()} first"
    if stage_id == "stage_l2" and not config.llm_settings()["api_key"]:
        return False, "needs VERITY_LLM_API_KEY"
    if (
        stage_id == "stage_execute"
        and state.get("stage_human_review")
        and state["stage_human_review"].state != stages.SEALED
    ):
        return False, "needs a sealed rule pack"
    return True, ""
