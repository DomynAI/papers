# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""VERITY Level 2 — FD-Guided LLM Rule Synthesis (FGLRS) engine.

Pure-library package. The public entry point is :func:`synthesize_level2`, which
the review workspace's stage 5 runner (`level2.runner`) calls.

The LLM client is *injected* (`LLMAdapter`); the engine imports nothing from
`verity_builder/llm/`, which is what keeps it deterministically testable with a
recorded/mock adapter (see `schemas.RecordedLLMAdapter`).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from verity_builder.core.artifacts import ArtifactRepository
from verity_builder.level2.consistency import (
    ConsistencyResult,
    confidence_score,
    run_self_consistency,
    structural_agreement,
)
from verity_builder.level2.consistency import _get_embedder as _consistency_embedder
from verity_builder.level2.domain import apply_human_inputs, infer_domain
from verity_builder.level2.dpp import SCORE_DIMS, _embed_l0_rules, build_kernel, dpp_select, score_vector
from verity_builder.level2.packer import batch_bundles, estimate_tokens, pack_all, pack_context
from verity_builder.level2.sampler import select_samples
from verity_builder.level2.schemas import (
    ARTEFACT_CONTEXT_BUNDLES,
    ARTEFACT_L2_META,
    ARTEFACT_RULE_CATALOG_L2,
    ARTEFACT_RULE_CATALOG_L2_CONJECTURED,
    ARTEFACT_STREAMS,
    ContextBundle,
    DomainFingerprint,
    Level2Config,
    Level2Rule,
    LLMAdapter,
    RecordedLLMAdapter,
    RowSample,
    Signal,
    TabCoTResult,
    TabCoTRow,
)
from verity_builder.level2.signals import collect_signals
from verity_builder.level2.streams_l2 import build_stream1, build_stream2, build_stream3, regenerate_streams
from verity_builder.level2.tabcot import build_tabcot_prompt, parse_tabcot, run_tabcot_once
from verity_builder.level2.typing import (
    build_rules,
    classify_rule,
    final_score,
    l0_redundancy,
    rank_score,
    write_catalog,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pandas as pd

_logger = logging.getLogger(__name__)

__all__ = [
    "SCORE_DIMS",
    "ConsistencyResult",
    "ContextBundle",
    "DomainFingerprint",
    "LLMAdapter",
    "Level2Config",
    "Level2Rule",
    "RecordedLLMAdapter",
    "RowSample",
    "Signal",
    "TabCoTResult",
    "TabCoTRow",
    "_embed_l0_rules",
    "apply_human_inputs",
    "batch_bundles",
    "build_kernel",
    "build_rules",
    "build_stream1",
    "build_stream2",
    "build_stream3",
    "build_tabcot_prompt",
    "classify_rule",
    "confidence_score",
    "dpp_select",
    "estimate_tokens",
    "final_score",
    "l0_redundancy",
    "pack_all",
    "pack_context",
    "parse_tabcot",
    "rank_score",
    "regenerate_streams",
    "run_self_consistency",
    "run_tabcot_once",
    "score_vector",
    "structural_agreement",
    "synthesize_level2",
    "write_catalog",
]


def _selection_columns(signals: list[Signal], tables_dir: Path) -> dict[str, list[str]]:
    """Per table, the LHS+RHS columns its signals actually read to *choose* rows.

    Sampling only needs these columns to stratify; the full content of the <=7
    chosen rows is read on demand by the sampler. Reading just this projection
    (instead of the whole wide table) is what bounds the sampler's memory on large
    tables. Columns are filtered against the Parquet footer schema so a stale
    signal referencing a dropped column never forces a column error.
    """
    import pyarrow.parquet as pq

    schema_names: dict[str, set[str]] = {}
    needed: dict[str, set[str]] = {}
    for signal in signals:
        path = tables_dir / f"{signal.table}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw table for Level 2: {path}")
        if signal.table not in schema_names:
            schema_names[signal.table] = set(pq.read_schema(path).names)
            needed[signal.table] = set()
        names = schema_names[signal.table]
        for col in [*signal.lhs, *([signal.rhs] if signal.rhs else [])]:
            if col in names:
                needed[signal.table].add(col)
    return {tbl: sorted(cols) for tbl, cols in needed.items()}


def synthesize_level2(
    run_dir: Path,
    *,
    seed: int,
    version: str,
    config: Level2Config,
    llm: LLMAdapter,
    on_event: Callable[[dict], None] | None = None,
    domain_override: str | None = None,
    human_notes: str | None = None,
) -> dict:
    """Run the full Level 2 synthesis pipeline and write the `07_*` artefacts.

    ``on_event`` is an optional progress hook. When given, the engine calls it at
    every sub-stage boundary (and once per bundle during the self-consistency
    loop) with a small dict ``{"stage", "phase", ...}``. It is purely
    observational — exceptions raised by the hook are swallowed so a buggy UI
    callback can never corrupt the run.

    ``domain_override`` / ``human_notes`` are optional human-in-the-loop inputs for
    the domain step. The LLM still detects the domain first; a non-empty override
    then replaces a wrong machine-inferred domain (so it does **not** propagate into
    the contextual rules or the regenerated streams), and the notes are folded into
    the context bundles and Stream 3. Both are applied even when the domain
    fingerprint is reused from cache, so a re-run can correct a prior detection
    without re-issuing the inference call.
    """
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()
    had_prior_l2_outputs = (run_path / ARTEFACT_CONTEXT_BUNDLES).exists()

    def _emit(stage: str, phase: str, **info: Any) -> None:
        if on_event is None:
            return
        try:
            on_event({"stage": stage, "phase": phase, **info})
        except Exception:
            pass

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    _emit("signals", "start")
    profiling_pack = _load_json(run_path / "01_profiling_pack.json")
    l0_catalog = _load_json(run_path / "04_rule_catalog_L0.json")
    issues = _load_json(run_path / "02_pre_existing_issues.json", default={})

    all_signals = collect_signals(
        profiling_pack,
        l0_catalog,
        replace(config, max_signals=max(int(config.max_signals), 10_000)),
    )
    signals = list(all_signals[: int(config.max_signals)])
    timings["signal_collection"] = time.perf_counter() - t0
    _emit(
        "signals",
        "end",
        n_collected=len(all_signals),
        n_kept=len(signals),
        n_dropped=max(0, len(all_signals) - len(signals)),
        seconds=timings["signal_collection"],
    )

    t_domain = time.perf_counter()
    _emit("domain", "start")
    table_id = _domain_table_id(profiling_pack, signals)
    fingerprint = _neutral_fingerprint()
    cached_fingerprint = _load_cached_fingerprint(run_path)
    domain_from_cache = False
    if cached_fingerprint is not None:
        fingerprint = cached_fingerprint
        domain_from_cache = True
    elif table_id is not None and signals:
        fingerprint = infer_domain(
            profiling_pack,
            table_id,
            llm,
            config,
            domain_override=domain_override,
            human_notes=human_notes,
        )
    # Apply human corrections on top of a cached/neutral fingerprint too, so a
    # re-run can fix a wrong domain (or attach notes) without re-detecting.
    if domain_override or human_notes:
        fingerprint = apply_human_inputs(
            fingerprint,
            domain_override=domain_override,
            human_notes=human_notes,
        )
    timings["domain_inference"] = time.perf_counter() - t_domain
    _emit(
        "domain",
        "end",
        domain_tag=fingerprint.domain_tag,
        confidence=fingerprint.confidence,
        from_cache=domain_from_cache,
        human_override=bool(fingerprint.human_override),
        human_notes=fingerprint.human_notes,
        seconds=timings["domain_inference"],
    )

    t_sampling = time.perf_counter()
    _emit("sampling", "start", n_signals=len(signals))
    import pandas as pd

    masked_rows = _masked_rows_by_table(issues)
    tables_dir = run_path / "00_tables"
    selection_cols = _selection_columns(signals, tables_dir)
    # Projected selection frames (LHS+RHS only), one per table — never the wide
    # table. Indexed by the 0-based physical row id (a plain read's RangeIndex),
    # which is the id space ``masked_rows`` and the sampler's row fetch use.
    frames: dict[str, pd.DataFrame] = {}
    samples: dict[str, list[RowSample]] = {}
    total_signals = len(signals)
    for idx, signal in enumerate(signals):
        table_path = tables_dir / f"{signal.table}.parquet"
        if signal.table not in frames:
            _emit(
                "sampling",
                "progress",
                done=idx,
                total=total_signals,
                table=signal.table,
                loading=True,
            )
            cols = selection_cols.get(signal.table) or []
            frames[signal.table] = pd.read_parquet(table_path, columns=cols) if cols else pd.DataFrame()
        samples[signal.signal_id] = select_samples(
            signal,
            frames[signal.table],
            table_path,
            masked_rows.get(signal.table, set()),
            config,
            rng_seed=seed,
        )
        _emit(
            "sampling",
            "progress",
            done=idx + 1,
            total=total_signals,
            table=signal.table,
            signal_type=getattr(signal, "signal_type", ""),
            loading=False,
        )
    timings["sample_selection"] = time.perf_counter() - t_sampling
    _emit(
        "sampling",
        "end",
        n_signals=len(signals),
        n_rows=sum(len(rows) for rows in samples.values()),
        seconds=timings["sample_selection"],
    )

    t_pack = time.perf_counter()
    _emit("packing", "start", n_signals=len(signals))
    bundles = pack_all(signals, samples, fingerprint, profiling_pack, l0_catalog, config)
    _write_context_bundles(run_path, bundles, version)
    timings["context_packing"] = time.perf_counter() - t_pack
    _emit(
        "packing",
        "end",
        n_bundles=len(bundles),
        total_tokens=sum(int(b.token_estimate or 0) for b in bundles),
        seconds=timings["context_packing"],
    )

    t_consistency = time.perf_counter()
    workers = max(1, int(getattr(config, "max_workers", 1) or 1))
    total_bundles = len(bundles)
    _emit("self_consistency", "start", n_bundles=total_bundles, n_runs=int(config.n_self_consistency), workers=workers)
    l0_crosscheck_cache: dict = {}
    skipped_signals: list[dict[str, str]] = []
    time_budget_exceeded = False
    # Store each result at its bundle index so the candidate order — and hence the
    # DPP/typing output — is identical regardless of completion order under threads.
    results_by_index: list = [None] * total_bundles

    def _emit_progress(done_count: int, bundle: ContextBundle, result: Any) -> None:
        candidate = result.get("candidate_result") if isinstance(result, dict) else None
        raw_preview = str(getattr(candidate, "raw_text", "") or "")[:4000] if candidate is not None else ""
        _emit(
            "self_consistency",
            "progress",
            done=done_count,
            total=total_bundles,
            bundle_id=bundle.bundle_id,
            signal_type=bundle.signal.signal_type,
            source=bundle.signal.source,
            table=bundle.signal.table,
            columns=list(bundle.signal.columns),
            confidence=result.get("confidence_score"),
            predicate=result.get("formal_predicate"),
            n_parse_failures=result.get("n_parse_failures"),
            raw_preview=raw_preview,
        )

    def _record_skip(bundle: ContextBundle, exc: BaseException, done_count: int) -> None:
        skipped_signals.append(
            {"signal_id": bundle.signal.signal_id, "bundle_id": bundle.bundle_id, "reason": str(exc)}
        )
        _emit(
            "self_consistency",
            "skipped",
            done=done_count,
            total=total_bundles,
            bundle_id=bundle.bundle_id,
            reason=str(exc),
            signal_text=bundle.signal.signal_text or "",
        )

    with _pushd(run_path):
        if workers == 1:
            for index, bundle in enumerate(bundles):
                if _time_budget_exceeded(started_at, config.time_budget_s):
                    time_budget_exceeded = True
                    _emit("self_consistency", "budget_exceeded", done=index, total=total_bundles)
                    break
                # Skip the oracle for suppressed (vacuous) signals.
                if getattr(bundle.signal, "suppressed", False):
                    _record_skip(
                        bundle, RuntimeError(f"suppressed: {bundle.signal.trivial_reason or 'vacuous'}"), index + 1
                    )
                    continue
                try:
                    result = run_self_consistency(bundle, llm, config, l0_crosscheck_cache=l0_crosscheck_cache)
                    results_by_index[index] = result
                    _emit_progress(index + 1, bundle, result)
                except Exception as exc:
                    _record_skip(bundle, exc, index + 1)
        else:
            # Run each bundle's N runs sequentially in one worker (max_workers=1), so
            # max_workers caps total LLM concurrency rather than workers x N, and only one
            # thread writes a bundle's 07_l2_tab_cot/<id>.json file. Threads may miss a
            # reuse in the shared l0_crosscheck_cache; the FD bundle then re-derives it.
            worker_config = replace(config, max_workers=1)
            # Pre-warm the shared sentence-transformer so worker threads don't race on
            # its lazy first-time load (and don't load it more than once).
            _consistency_embedder(config.embedding_model)
            done = 0
            executor = ThreadPoolExecutor(max_workers=workers)
            # Skip the oracle for suppressed (vacuous) signals.
            live_bundles = [
                (index, bundle)
                for index, bundle in enumerate(bundles)
                if not getattr(bundle.signal, "suppressed", False)
            ]
            for index, bundle in enumerate(bundles):
                if getattr(bundle.signal, "suppressed", False):
                    _record_skip(bundle, RuntimeError(f"suppressed: {bundle.signal.trivial_reason or 'vacuous'}"), 0)
            try:
                future_to_item = {
                    executor.submit(
                        run_self_consistency, bundle, llm, worker_config, l0_crosscheck_cache=l0_crosscheck_cache
                    ): (index, bundle)
                    for index, bundle in live_bundles
                }
                for future in as_completed(future_to_item):
                    index, bundle = future_to_item[future]
                    done += 1
                    if _time_budget_exceeded(started_at, config.time_budget_s):
                        time_budget_exceeded = True
                        for pending in future_to_item:
                            pending.cancel()
                        _emit("self_consistency", "budget_exceeded", done=done, total=total_bundles)
                        try:
                            result = future.result()
                            results_by_index[index] = result
                        except Exception:
                            pass
                        break
                    try:
                        result = future.result()
                        results_by_index[index] = result
                        _emit_progress(done, bundle, result)
                    except Exception as exc:
                        _record_skip(bundle, exc, done)
            finally:
                # cancel_futures=True drops queued-but-unstarted work; wait=False
                # lets already-running threads finish in the background rather than
                # blocking the pipeline when the time budget fires mid-run.
                executor.shutdown(wait=False, cancel_futures=True)

    candidates = [result for result in results_by_index if result is not None]

    # Optional enriched second pass for ambiguous candidates.
    n_second_pass = 0
    second_pass_bundle_ids: list[str] = []
    second_pass_failed_bundle_ids: list[str] = []
    enriched_by_id: dict[str, ContextBundle] = {}
    if getattr(config, "enable_second_pass", False):
        bundle_by_id = {b.bundle_id: b for b in bundles}
        with _pushd(run_path):
            for idx, candidate in enumerate(candidates):
                if not _is_second_pass_ambiguous(candidate, config):
                    continue
                bundle_id = str(candidate.get("bundle_id") or "")
                bundle = bundle_by_id.get(bundle_id)
                if bundle is None:
                    continue
                signal = bundle.signal
                enriched_bundle = pack_context(
                    signal=signal,
                    samples=samples.get(signal.signal_id, []),
                    fingerprint=fingerprint,
                    profiling_pack=profiling_pack,
                    l0_catalog=l0_catalog,
                    config=config,
                    enriched=True,
                )
                try:
                    # Pass 2 overwrites this bundle's 07_l2_tab_cot/<id>.json run file.
                    pass2_result = run_self_consistency(
                        enriched_bundle, llm, config, l0_crosscheck_cache=l0_crosscheck_cache
                    )
                    candidates[idx] = pass2_result
                    enriched_by_id[bundle_id] = enriched_bundle
                    n_second_pass += 1
                    second_pass_bundle_ids.append(bundle_id)
                except Exception:
                    # The bundle keeps its first-pass result; the failure is logged
                    # and listed in the stage 5 metadata so it stays visible.
                    _logger.warning("second-pass self-consistency failed for bundle %s", bundle_id, exc_info=True)
                    second_pass_failed_bundle_ids.append(bundle_id)
        _emit("self_consistency", "second_pass", n_redo=n_second_pass, bundle_ids=second_pass_bundle_ids)
        # Re-write the context bundles with the enriched (pass-2) bundles substituted
        # in, carrying violation_summary; bump the schema to 1.1 (additive).
        if enriched_by_id:
            merged_bundles = [enriched_by_id.get(b.bundle_id, b) for b in bundles]
            _write_context_bundles(
                run_path,
                merged_bundles,
                version,
                schema_version="l2_context_bundles/1.1",
            )

    timings["self_consistency"] = time.perf_counter() - t_consistency
    _emit(
        "self_consistency",
        "end",
        n_candidates=len(candidates),
        n_skipped=len(skipped_signals),
        n_second_pass=n_second_pass,
        seconds=timings["self_consistency"],
    )

    t_dpp = time.perf_counter()
    _emit("dpp", "start", n_candidates=len(candidates))
    embedder = _consistency_embedder(config.embedding_model)
    l0_embeddings, _ = _embed_l0_rules(l0_catalog, embedder=embedder)
    vectors = (
        np.asarray(
            [
                score_vector(candidate, l0_catalog, profiling_pack, embedder=embedder, l0_embeddings=l0_embeddings)
                for candidate in candidates
            ],
            dtype=np.float64,
        )
        if candidates
        else np.zeros((0, len(SCORE_DIMS)), dtype=np.float64)
    )
    selected, interestingness = dpp_select(candidates, vectors, config)
    timings["dpp"] = time.perf_counter() - t_dpp
    _emit("dpp", "end", n_selected=len(selected) if selected is not None else 0, seconds=timings["dpp"])

    t_typing = time.perf_counter()
    _emit("typing", "start", n_candidates=len(candidates))
    rules = build_rules(candidates, interestingness, selected, l0_catalog, config, embedder=embedder)
    repo = ArtifactRepository(
        db_url=os.getenv("VERITY_DB_URL", "sqlite:///verity_builder.db"),
        root=run_path.parent,
    )
    meta = {
        "run_id": run_path.name,
        "seed": seed,
        "pipeline_version": version,
        "timings_s": timings,
        "n_signals_in": len(all_signals),
        "n_signals_dropped": max(0, len(all_signals) - len(signals)),
        "n_parse_failures": sum(int(candidate.get("n_parse_failures", 0) or 0) for candidate in candidates),
        "config": config,
        "oracle_model": config.oracle_model,
        "domain_inferred": fingerprint.domain_tag,
        "domain_confidence": fingerprint.confidence,
        "domain_human_override": bool(fingerprint.human_override),
        "domain_human_notes": fingerprint.human_notes,
        "domain_llm_inferred": str((fingerprint.evidence or {}).get("llm_domain_tag") or ""),
        "skipped_signals": skipped_signals,
        "time_budget_exceeded": time_budget_exceeded,
        "n_second_pass": n_second_pass,
        "second_pass_bundle_ids": second_pass_bundle_ids,
        # Shows whether adaptive self-consistency stopped early.
        "runs_per_bundle": _runs_per_bundle_distribution(candidates),
    }
    if second_pass_failed_bundle_ids:
        meta["second_pass_failed_bundle_ids"] = second_pass_failed_bundle_ids
    write_catalog(rules, run_path, repo, meta)
    timings["typing"] = time.perf_counter() - t_typing
    _emit("typing", "end", n_rules=len(rules), seconds=timings["typing"])

    t_streams = time.perf_counter()
    primary_catalog = _load_json(run_path / ARTEFACT_RULE_CATALOG_L2, default={})
    reused_streams = bool(had_prior_l2_outputs and _can_reuse_streams(run_path))
    _emit("streams", "start", reused=reused_streams)
    if not reused_streams:
        regenerate_streams(run_path, llm, config, primary_catalog, repo=repo)
    timings["stream_regeneration"] = time.perf_counter() - t_streams
    _emit("streams", "end", reused=reused_streams, seconds=timings["stream_regeneration"])

    meta["timings_s"] = timings
    _rewrite_meta_timings(run_path / ARTEFACT_L2_META, timings)

    primary_rules = sum(len(items) for items in (primary_catalog.get("tiers") or {}).values())
    conjectured_doc = _load_json(run_path / ARTEFACT_RULE_CATALOG_L2_CONJECTURED, default={})
    return {
        "run_dir": str(run_path),
        "n_rules": primary_rules,
        "n_conjectured": len(conjectured_doc.get("rules") or []),
        "n_signals": len(signals),
        "n_signals_dropped": max(0, len(all_signals) - len(signals)),
        "n_signals_skipped": len(skipped_signals),
        "domain_inferred": fingerprint.domain_tag,
        "domain_confidence": fingerprint.confidence,
        "time_budget_exceeded": time_budget_exceeded,
        "timings_s": timings,
        "paths": {
            "context_bundles": str(run_path / ARTEFACT_CONTEXT_BUNDLES),
            "catalog": str(run_path / ARTEFACT_RULE_CATALOG_L2),
            "catalog_conjectured": str(run_path / ARTEFACT_RULE_CATALOG_L2_CONJECTURED),
            "meta": str(run_path / ARTEFACT_L2_META),
        },
    }


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _masked_rows_by_table(issues: dict) -> dict[str, set[int]]:
    tables = issues.get("tables") or {}
    out: dict[str, set[int]] = {}
    for table_id, table_data in tables.items():
        cell_map = (table_data or {}).get("cells_flagged") or {}
        rows: set[int] = set()
        for column_data in cell_map.values():
            for row_id in (column_data or {}).get("row_ids") or []:
                try:
                    rows.add(int(row_id))
                except (TypeError, ValueError):
                    continue
        out[str(table_id)] = rows
    return out


def _domain_table_id(profiling_pack: dict, signals: list[Signal]) -> str | None:
    if signals:
        return str(signals[0].table)
    tables = sorted((profiling_pack.get("tables") or {}).keys())
    return str(tables[0]) if tables else None


def _neutral_fingerprint() -> DomainFingerprint:
    return DomainFingerprint(
        domain_tag="",
        confidence=0.0,
        semantic_type_distribution={},
        temporal_patterns=[],
        column_name_tokens={},
        evidence={
            "distinct_samples_sent": {},
            "prompt_hash": None,
            "raw_llm_json": None,
            "masked": True,
        },
    )


def _write_context_bundles(
    run_dir: Path,
    bundles: list[ContextBundle],
    version: str,
    *,
    schema_version: str = "l2_context_bundles/1.0",
) -> None:
    # Drop ``violation_summary`` when None (pass-1 bundles), so a run without the second
    # pass writes the 1.0 schema. Other Optional fields (e.g. signal.rhs) keep their null.
    def _dump(bundle: ContextBundle) -> dict:
        doc = bundle.model_dump(mode="json")
        if doc.get("violation_summary") is None:
            doc.pop("violation_summary", None)
        return doc

    payload = {
        "schema_version": schema_version,
        "pipeline_version": version,
        "bundles": [_dump(bundle) for bundle in bundles],
        "_meta": {
            "run_id": run_dir.name,
            "n_bundles": len(bundles),
        },
    }
    (run_dir / ARTEFACT_CONTEXT_BUNDLES).write_text(json.dumps(payload, indent=2, sort_keys=False))


def _time_budget_exceeded(started_at: float, budget_s: int) -> bool:
    try:
        if int(budget_s) <= 0:
            return False  # 0 = no limit
        return (time.perf_counter() - float(started_at)) >= float(budget_s)
    except (TypeError, ValueError):
        return False


def _rewrite_meta_timings(path: Path, timings: dict[str, float]) -> None:
    doc = _load_json(path, default={})
    doc["timings_s"] = {key: float(value) for key, value in timings.items()}
    path.write_text(json.dumps(doc, indent=2, sort_keys=False))


def _load_cached_fingerprint(run_dir: Path) -> DomainFingerprint | None:
    path = run_dir / ARTEFACT_CONTEXT_BUNDLES
    if not path.exists():
        return None
    payload = _load_json(path, default={})
    bundles = list(payload.get("bundles") or [])
    if not bundles:
        return None
    dataset_fingerprint = dict((bundles[0] or {}).get("dataset_fingerprint") or {})
    if not dataset_fingerprint:
        return None
    try:
        fingerprint = DomainFingerprint.model_validate(dataset_fingerprint)
    except Exception:
        return None
    # Do not replay an *unsuccessful* cached inference (empty tag, zero confidence,
    # or a recorded parse failure). Otherwise a one-off bad domain call — e.g. an
    # earlier run that truncated before the JSON and degraded to general/0.0 — gets
    # baked into the bundles forever. Returning None forces a fresh inference.
    evidence = dict(fingerprint.evidence or {})
    raw_llm = evidence.get("raw_llm_json")
    parse_failed = isinstance(raw_llm, dict) and bool(raw_llm.get("parse_failed"))
    if not str(fingerprint.domain_tag or "").strip() or float(fingerprint.confidence or 0.0) <= 0.0 or parse_failed:
        return None
    return fingerprint


def _can_reuse_streams(run_dir: Path) -> bool:
    return all((run_dir / name).exists() for name in ARTEFACT_STREAMS)


@contextmanager
def _pushd(path: Path) -> Iterator[None]:
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _runs_per_bundle_distribution(candidates: list[dict]) -> dict:
    """Min, median and max of the Tab-CoT runs actually executed per bundle.

    Under adaptive self-consistency each bundle stops early once the last
    ``sc_stable_window`` runs agree, so this is ``<= n_self_consistency``. Returned
    as a small dict for ``07_l2_meta.json`` observability; empty when no candidates.
    """
    counts = sorted(int(c.get("n_runs", 0) or 0) + int(c.get("n_parse_failures", 0) or 0) for c in candidates)
    if not counts:
        return {"min": 0, "median": 0, "max": 0, "n_bundles": 0}
    mid = len(counts) // 2
    median = counts[mid] if len(counts) % 2 else (counts[mid - 1] + counts[mid]) / 2
    return {
        "min": counts[0],
        "median": median,
        "max": counts[-1],
        "n_bundles": len(counts),
    }


# Structural single-column signal families. When these agree
# unanimously across the N runs they are already confident and must NOT be re-run.
_STRUCTURAL_SIGNAL_TYPES = frozenset({"COMPLETENESS", "FORMAT", "UNIQUENESS", "RANGE"})


def _is_second_pass_ambiguous(candidate: dict, config: Level2Config) -> bool:
    """Return True when a pass-1 candidate is ambiguous enough for an enriched pass-2 bundle.

    Ambiguous = the weakest per-step agreement is at/below ``second_pass_agreement_max``
    OR the predicate confidence is below ``conf_hard`` — *except* a structural rule
    (COMPLETENESS/FORMAT/UNIQUENESS/RANGE) that agreed unanimously, which is confident
    and is never re-run. Uses the real per-step agreement when present and
    falls back to the structural agreement rate otherwise.
    """
    signal = candidate.get("signal")
    signal_type = str(getattr(signal, "signal_type", "") or "").upper()
    structural = signal_type in _STRUCTURAL_SIGNAL_TYPES

    per_step = candidate.get("agreement_by_step") or {}
    if per_step:
        min_agree = min(float(v) for v in per_step.values())
    else:
        min_agree = float(candidate.get("structural_agreement_rate") or 0.0)

    threshold = float(getattr(config, "second_pass_agreement_max", 0.75))
    uncertain = float(candidate.get("confidence_score") or 0.0) < float(getattr(config, "conf_hard", 0.85))
    unanimous_structural = structural and min_agree >= 0.999
    return (min_agree <= threshold or uncertain) and not unanimous_structural
