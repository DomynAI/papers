# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: self-consistency scoring over repeated Tab-CoT runs."""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypedDict

import numpy as np

from verity_builder.level2.schemas import (
    ARTEFACT_TAB_COT_DIR,
    ContextBundle,
    Level2Config,
    LLMAdapter,
    Signal,
    TabCoTResult,
)
from verity_builder.level2.tabcot import run_tabcot_batch, run_tabcot_once


class ConsistencyResult(TypedDict):
    """Self-consistency outcome for one context bundle: the chosen run, agreement scores and consensus."""

    bundle_id: str
    signal: Signal
    table: str
    columns: list[str]
    natural_language: str
    domain_inferred: str
    domain_confidence: float
    formal_predicate: str
    rule_type: str
    causal_direction: str
    violation_type: str
    range_assessment: dict
    candidate_predicate: str
    candidate_result: TabCoTResult
    confidence_score: float
    structural_agreement_rate: float
    field_agreement: dict[str, float]
    causal_causal_runs: int
    n_runs: int
    n_parse_failures: int
    runs_ref: str
    struct_flag: bool
    agreement_by_step: dict
    disagreement_axis: dict
    # Consensus review judgment: modal vote over the per-run Step-9 fields.
    consensus_validity: str
    consensus_utility: str
    consensus_vacuity: str
    consensus_correction: dict


_EMBEDDER = None
_EMBEDDER_NAME = None
#: Hugging Face revision of each embedding model, so stability scores do not move
#: when the model repository is updated. This is the revision the reported runs used.
_EMBEDDING_REVISIONS = {
    "all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}
# A SentenceTransformer/torch forward pass is not thread-safe: concurrent
# ``encode`` calls on one shared model from the self-consistency worker pool
# corrupt torch's native state and segfault (intermittently, with a leaked
# semaphore at shutdown). Serialise every encode on the shared model through
# this lock; the cost is negligible since workers spend their time on LLM I/O.
_EMBED_LOCK = threading.Lock()


def _get_embedder(model_name: str) -> Any:
    """Load SentenceTransformer ``model_name`` once and reuse it until the name changes.

    Names in ``_EMBEDDING_REVISIONS`` load at their pinned revision; any other name loads the latest.
    """
    global _EMBEDDER, _EMBEDDER_NAME
    with _EMBED_LOCK:
        if _EMBEDDER is None or model_name != _EMBEDDER_NAME:
            from sentence_transformers import SentenceTransformer

            # One torch thread: with multiple worker threads each driving the
            # model, the per-call intra-op pool would oversubscribe the (already
            # duplicated, torch + sklearn) OpenMP runtime — another crash source.
            try:
                import torch

                torch.set_num_threads(1)
            except Exception:
                pass
            _EMBEDDER = SentenceTransformer(model_name, revision=_EMBEDDING_REVISIONS.get(model_name))
            if hasattr(_EMBEDDER, "eval"):
                _EMBEDDER.eval()
            _EMBEDDER_NAME = model_name
        return _EMBEDDER


def _encode(embedder: Any, items: Any, **kwargs: Any) -> Any:
    """Call ``embedder.encode`` under :data:`_EMBED_LOCK`.

    The lock keeps two threads from driving the shared model at once (see the lock's note).
    """
    with _EMBED_LOCK:
        return embedder.encode(items, **kwargs)


def _has_converged(parsed: list[TabCoTResult], window: int) -> bool:
    """Return True when the last `window` parsed results all agree on (rule_type, formal_predicate).

    Pure function of its arguments — no clock/RNG — so recorded-replay stays reproducible.
    """
    if window <= 0 or len(parsed) < window:
        return False
    recent = parsed[-window:]
    return (
        len({str(r.rule_type or "") for r in recent}) == 1 and len({str(r.formal_predicate or "") for r in recent}) == 1
    )


def run_self_consistency(
    bundle: ContextBundle,
    llm: LLMAdapter,
    config: Level2Config,
    *,
    l0_crosscheck_cache: dict,
) -> ConsistencyResult:
    """N Tab-CoT runs -> confidence + structural agreement + candidate rule.

    After ``sc_min_runs`` initial runs, checks convergence every run (sequential)
    or every chunk (concurrent) using ``_has_converged`` and stops early when the last
    ``sc_stable_window`` parsed results agree on (rule_type, formal_predicate).
    """
    # Run the N oracle calls in order when config.max_workers is 1, else fetch each chunk
    # of runs at once, across threads or in one n-sample request. Level2Config.max_workers
    # says why 1 is the default.
    n_runs_total = int(config.n_self_consistency)
    sc_min_runs = max(1, int(getattr(config, "sc_min_runs", 4) or 4))
    sc_stable_window = max(1, int(getattr(config, "sc_stable_window", 3) or 3))
    inner_workers = n_runs_total if int(getattr(config, "max_workers", 1) or 1) > 1 else 1
    results: list[TabCoTResult] = []
    errors: list[Exception] = []
    if inner_workers <= 1:
        for run_index in range(n_runs_total):
            try:
                results.append(
                    run_tabcot_once(
                        bundle,
                        llm,
                        config,
                        run_index=run_index,
                        l0_crosscheck_cache=l0_crosscheck_cache,
                        reasoning_mode="on",
                    )
                )
            except Exception as exc:
                errors.append(exc)
            if run_index + 1 >= sc_min_runs:
                parsed_so_far = sorted(
                    (r for r in results if not r.parsing_failure),
                    key=lambda r: r.run_index,
                )
                if _has_converged(parsed_so_far, sc_stable_window):
                    break
    else:
        chunk_size = sc_min_runs
        run_index_start = 0
        n_sampling = bool(getattr(config, "gateway_supports_n", False)) and hasattr(llm, "complete_n")
        while run_index_start < n_runs_total:
            chunk_end = min(run_index_start + chunk_size, n_runs_total)
            run_indices = list(range(run_index_start, chunk_end))
            if n_sampling:
                # Fetch the whole chunk in one n-sample request.
                try:
                    chunk_results = run_tabcot_batch(
                        bundle,
                        llm,
                        config,
                        run_indices=run_indices,
                        l0_crosscheck_cache=l0_crosscheck_cache,
                        reasoning_mode="on",
                    )
                    results.extend(chunk_results)
                except Exception as exc:
                    errors.append(exc)
            else:
                with ThreadPoolExecutor(max_workers=inner_workers) as inner_pool:
                    futures = {
                        inner_pool.submit(
                            run_tabcot_once,
                            bundle,
                            llm,
                            config,
                            run_index=run_index,
                            l0_crosscheck_cache=l0_crosscheck_cache,
                            reasoning_mode="on",
                        ): run_index
                        for run_index in run_indices
                    }
                    for future in as_completed(futures):
                        try:
                            results.append(future.result())
                        except Exception as exc:
                            errors.append(exc)
            run_index_start = chunk_end
            parsed_so_far = sorted(
                (r for r in results if not r.parsing_failure),
                key=lambda r: r.run_index,
            )
            if _has_converged(parsed_so_far, sc_stable_window):
                break

    # Every run errored (e.g. the oracle is down for this signal) — propagate so the
    # orchestrator records a skip rather than emitting a hollow zero-confidence rule.
    # This is distinct from "the oracle answered but the answer was unparseable", which
    # yields parsed==[] below with the failures merely counted.
    if not results and errors:
        raise errors[0]

    # Sort by run_index before scoring, so the embedding-matrix row order, and with it
    # the floating-point sum in ``confidence_score`` (np.sum is not associative), is
    # bit-identical whatever order ``as_completed`` yields the threads' results in.
    parsed = sorted((result for result in results if not result.parsing_failure), key=lambda result: result.run_index)
    failed = [result for result in results if result.parsing_failure]

    if not parsed:
        domain_inferred, domain_confidence = _domain_metadata(bundle, None)
        empty = TabCoTResult(
            bundle_id=bundle.bundle_id,
            run_index=0,
            rows=[],
            parsing_failure=True,
            raw_text="",
            reasoning_mode="on",
        )
        return {
            "bundle_id": bundle.bundle_id,
            "signal": bundle.signal,
            "table": bundle.signal.table,
            "columns": list(bundle.signal.columns),
            "natural_language": bundle.signal.signal_text,
            "domain_inferred": domain_inferred,
            "domain_confidence": domain_confidence,
            "formal_predicate": "",
            "rule_type": "",
            "causal_direction": "",
            "violation_type": "",
            "range_assessment": {},
            "candidate_predicate": "",
            "candidate_result": empty,
            "confidence_score": 0.0,
            "structural_agreement_rate": 0.0,
            "field_agreement": {"rule_type": 0.0, "violation_type": 0.0, "causal_direction": 0.0},
            "causal_causal_runs": 0,
            "n_runs": 0,
            "n_parse_failures": len(failed),
            "runs_ref": f"{ARTEFACT_TAB_COT_DIR}/{bundle.bundle_id}.json",
            "struct_flag": True,
            "agreement_by_step": {},
            "disagreement_axis": {},
            "consensus_validity": "uncertain",
            "consensus_utility": "none",
            "consensus_vacuity": "fires_normally",
            "consensus_correction": {},
        }

    embedder = _get_embedder(config.embedding_model)
    agreements = structural_agreement(parsed)
    per_step = per_step_agreement(parsed, embedder)
    confidence = confidence_score([result.formal_predicate for result in parsed], embedder) if len(parsed) >= 2 else 0.0
    candidate_result = _select_candidate(parsed, embedder)
    domain_inferred, domain_confidence = _domain_metadata(bundle, candidate_result)
    causal_causal_runs = sum(1 for result in parsed if result.causal_direction == "causal")
    min_agree_count = min(
        int(round(agreements["field_agreement"][field] * len(parsed))) for field in agreements["field_agreement"]
    )
    struct_flag = len(parsed) < 2 or min_agree_count < config.struct_agreement_min

    # Consensus Step-9 review judgment (modal vote, no LLM call).
    consensus_validity = _modal_value([str(r.validity or "uncertain") for r in parsed]) if parsed else "uncertain"
    consensus_utility = _modal_value([str(r.utility or "none") for r in parsed]) if parsed else "none"
    consensus_vacuity = (
        _modal_value([str(r.vacuity or "fires_normally") for r in parsed]) if parsed else "fires_normally"
    )
    # Take the correction whose predicate is modal among the runs that proposed one.
    _corrections = [dict(r.correction) for r in parsed if r.correction and r.correction.get("needed")]
    if _corrections:
        _preds = [str(c.get("formal_predicate") or "") for c in _corrections]
        _modal_pred = _modal_value(_preds)
        consensus_correction = next(
            (c for c in _corrections if c.get("formal_predicate") == _modal_pred),
            _corrections[0],
        )
    else:
        consensus_correction = {}

    return {
        "bundle_id": bundle.bundle_id,
        "signal": bundle.signal,
        "table": bundle.signal.table,
        "columns": list(bundle.signal.columns),
        "natural_language": bundle.signal.signal_text,
        "domain_inferred": domain_inferred,
        "domain_confidence": domain_confidence,
        "formal_predicate": candidate_result.formal_predicate,
        "rule_type": candidate_result.rule_type,
        "causal_direction": candidate_result.causal_direction,
        "violation_type": candidate_result.violation_type,
        "range_assessment": dict(candidate_result.range_assessment),
        "candidate_predicate": candidate_result.formal_predicate,
        "candidate_result": candidate_result,
        "confidence_score": confidence,
        "structural_agreement_rate": agreements["structural_agreement_rate"],
        "field_agreement": agreements["field_agreement"],
        "causal_causal_runs": causal_causal_runs,
        "n_runs": len(parsed),
        "n_parse_failures": len(failed),
        "runs_ref": f"{ARTEFACT_TAB_COT_DIR}/{bundle.bundle_id}.json",
        "struct_flag": struct_flag,
        "agreement_by_step": per_step["agreement_by_step"],
        "disagreement_axis": per_step["disagreement_axis"],
        "consensus_validity": consensus_validity,
        "consensus_utility": consensus_utility,
        "consensus_vacuity": consensus_vacuity,
        "consensus_correction": consensus_correction,
    }


def confidence_score(predicates: list[str], embedder: Any) -> float:
    """Mean pairwise cosine similarity of predicate embeddings."""
    if len(predicates) < 2:
        return 0.0
    embeddings = np.asarray(_encode(embedder, predicates, convert_to_numpy=True), dtype=float)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = embeddings / norms
    sims = unit @ unit.T
    n = len(predicates)
    score = float((np.sum(sims) - n) / (n * (n - 1)))
    return max(0.0, min(1.0, score))


def structural_agreement(results: list[TabCoTResult]) -> dict:
    """Per-field modal-agreement fractions over the 3 categorical fields."""
    fields = ("rule_type", "violation_type", "causal_direction")
    if not results:
        return {
            "field_agreement": dict.fromkeys(fields, 0.0),
            "structural_agreement_rate": 0.0,
        }
    field_agreement: dict[str, float] = {}
    for field in fields:
        values = [str(getattr(result, field) or "") for result in results]
        modal = _modal_value(values)
        field_agreement[field] = sum(value == modal for value in values) / len(values)
    return {
        "field_agreement": field_agreement,
        "structural_agreement_rate": min(field_agreement.values()),
    }


def per_step_agreement(results: list[TabCoTResult], embedder: Any) -> dict:
    """Per-step agreement scores and disagreement axis over N Tab-CoT runs."""
    if not results:
        return {"agreement_by_step": {}, "disagreement_axis": {}}

    _CATEGORICAL_STEPS = {
        2: "plausible",
        3: "causal",
        4: "violation_type",
        8: "rule_type",
    }
    _EMBEDDING_STEPS = {
        1: "domain_tag",
        5: "formal_predicate",
    }

    def _embedding_agreement(texts: list[str]) -> tuple[float, str, str]:
        """Mean pairwise cosine similarity; also return the two most-dissimilar strings."""
        if len(texts) < 2:
            return (0.0, "", "")
        embeddings = np.asarray(_encode(embedder, texts, convert_to_numpy=True), dtype=float)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = embeddings / norms
        sims = unit @ unit.T
        n = len(texts)
        score = float((np.sum(sims) - n) / (n * (n - 1)))
        score = max(0.0, min(1.0, score))
        min_sim = float("inf")
        modal_a, modal_b = "", ""
        for i in range(n):
            for j in range(i + 1, n):
                s = float(sims[i, j])
                if s < min_sim or (s == min_sim and texts[i] <= texts[j]):
                    min_sim = s
                    modal_a, modal_b = texts[i], texts[j]
        return (score, modal_a, modal_b)

    n = len(results)
    agreement_by_step: dict[int, float] = {}
    # Per-step data: (agreement, modal_a, modal_b)
    step_details: dict[int, tuple[float, str, str]] = {}

    for step in range(1, 9):
        conclusions = []
        for result in results:
            for row in result.rows:
                if row.step == step:
                    conclusions.append(row.conclusion or {})
                    break

        if step in _EMBEDDING_STEPS:
            field = _EMBEDDING_STEPS[step]
            texts = [str(c.get(field) or "") for c in conclusions]
            score, a, b = _embedding_agreement(texts)
            agreement_by_step[step] = score
            step_details[step] = (score, a, b)

        elif step in _CATEGORICAL_STEPS:
            field = _CATEGORICAL_STEPS[step]
            values = [str(c.get(field) or "") for c in conclusions]
            modal = _modal_value(values) if values else ""
            score = sum(v == modal for v in values) / n if n > 0 else 0.0
            # Top-two by count for disagreement axis (sort by (-count, value))
            counts = Counter(values)
            top_two = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:2]
            a = top_two[0][0] if len(top_two) > 0 else ""
            b = top_two[1][0] if len(top_two) > 1 else ""
            agreement_by_step[step] = score
            step_details[step] = (score, a, b)

        else:
            # Steps 6 and 7: fallback to structural_agreement_rate
            fallback = structural_agreement(results)["structural_agreement_rate"]
            agreement_by_step[step] = fallback
            step_details[step] = (fallback, "", "")

    # Disagreement axis: argmin step (tie-break: lowest step number)
    argmin_step = min(range(1, 9), key=lambda s: (agreement_by_step[s], s))
    min_score, modal_a, modal_b = step_details[argmin_step]
    disagreement_axis = {
        "step": argmin_step,
        "modal_a": modal_a,
        "modal_b": modal_b,
        "agreement": min_score,
    }

    return {
        "agreement_by_step": agreement_by_step,
        "disagreement_axis": disagreement_axis,
    }


def _modal_value(values: list[str]) -> str:
    counts = Counter(values)
    return min((-count, value) for value, count in counts.items())[1]


def _select_candidate(results: list[TabCoTResult], embedder: Any) -> TabCoTResult:
    grouped: dict[str, list[TabCoTResult]] = defaultdict(list)
    for result in results:
        grouped[result.formal_predicate].append(result)
    if len(grouped) == 1:
        predicate = next(iter(grouped))
        return min(grouped[predicate], key=lambda result: result.run_index)

    winner = min(
        grouped,
        key=lambda predicate: (
            -len(grouped[predicate]),
            -(
                confidence_score([result.formal_predicate for result in grouped[predicate]], embedder)
                if len(grouped[predicate]) > 1
                else 1.0
            ),
            predicate,
        ),
    )
    return min(grouped[winner], key=lambda result: result.run_index)


def _domain_metadata(bundle: ContextBundle, candidate_result: TabCoTResult | None) -> tuple[str, float]:
    dataset = bundle.dataset_fingerprint or {}
    domain_tag = str(dataset.get("domain_tag") or "")
    domain_conf = float(dataset.get("confidence") or 0.0)
    # A human-corrected domain is authoritative: do not let the Tab-CoT step-1
    # re-inference re-introduce a (possibly wrong) machine-inferred label.
    if bool(dataset.get("human_override")):
        return domain_tag, max(0.0, min(1.0, domain_conf))
    if candidate_result is not None:
        for row in candidate_result.rows:
            if row.step != 1:
                continue
            conclusion = row.conclusion or {}
            domain_tag = str(conclusion.get("domain_tag") or domain_tag)
            try:
                domain_conf = float(
                    conclusion.get("confidence") if conclusion.get("confidence") is not None else domain_conf  # pyright: ignore[reportArgumentType]
                )
            except (TypeError, ValueError):
                pass
            break
    return domain_tag, max(0.0, min(1.0, domain_conf))
