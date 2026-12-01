# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 2: schemas, config, and the injected-LLM contract.

This module is *type and contract definitions only* — it has no algorithm
beyond the per-model validation guards. Every later Level 2 step
(`signals`, `sampler`, `domain`, `packer`, `tabcot`, `consistency`, `dpp`,
`typing`, `streams_l2`) imports the names defined here verbatim.

The design contract:

- All pydantic models forbid extra keys (`extra="forbid"`) so a typo in a later
  step fails loudly, and round-trip through `model_dump(mode="json")`.
- `Level2Config` is a `frozen=True` dataclass so it is hashable and can be
  folded into per-signal RNG seeds (``sampler.py``) and run provenance (``typing.py``).
- The LLM client is *injected* via the `LLMAdapter` Protocol; the engine never
  talks to the gateway directly. The app passes `level2.runner.ProductionLLMAdapter`,
  which wraps `verity_builder.llm.client.LLMClient`. `RecordedLLMAdapter` is the
  determinism harness.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Every Level 2 model shares this strict config: unknown keys are rejected so a
# field rename in a later step surfaces as a ValidationError, not a silent drop.
_STRICT = ConfigDict(extra="forbid")


class Signal(BaseModel):
    """The unified L0+L1 rule signal, produced by ``signals.py``."""

    model_config = _STRICT

    signal_id: str  # stable, deterministic id (see signals.py)
    source: Literal["L0", "L1"]
    signal_type: Literal[
        "AFD",
        "FD",
        "PFD",
        "DC",
        "CFD",
        "IND",  # L1 relationship families
        "RANGE",
        "ORDERING",
        "COMPLETENESS",  # L0 statistical families
        "FORMAT",
        "UNIQUENESS",
        "REFERENTIAL",
        "CARDINALITY",
    ]
    table: str
    lhs: list[str]  # determinant columns ([] for single-col L0 / pure DC)
    rhs: str | None  # dependent / target column (None for DC)
    predicates: list[str]  # DC/CFD predicate atoms; [] otherwise
    signal_text: str  # natural language (nl_description / natural_language)
    support: dict  # {support_rate, g1, metric, metric_value}
    columns: list[str]  # every column the signal touches
    l0_rule_id: str | None  # set when source == "L0"
    l1_ref: dict | None  # originating L1 relationship dict when source == "L1"
    trivial_reason: str = ""  # "" | "constant_rhs" | "constant_lhs"
    suppressed: bool = False  # True → skip oracle; SUPPRESSED lane
    subsumed_by: str = ""  # canonical key of minimal LHS rule; "" if not subsumed
    reciprocal_of: str = ""  # canonical key of the kept direction (mirror only)
    bijection_note: str = ""  # set on KEPT direction: "A and B are 1:1 (bijective)"


class RowSample(BaseModel):
    """One stratified sample row, produced by ``sampler.py``."""

    model_config = _STRICT

    tier: Literal["modal", "residual", "boundary"]
    row: dict  # the raw row as a JSON-safe dict
    note: str  # human-readable why-this-row


class DomainFingerprint(BaseModel):
    """The auto-inferred dataset domain, produced by ``domain.py``."""

    model_config = _STRICT

    domain_tag: str  # "healthcare" | "finance" | ... | "" if masked
    confidence: float  # 0..1 ; 0.0 if masked
    semantic_type_distribution: dict  # {semantic_type: fraction} over columns
    temporal_patterns: list[str]  # e.g. ["monthly cadence on `posting_date`"]
    column_name_tokens: dict  # {col: [snake_case tokens]}
    evidence: dict  # {distinct_samples_sent, prompt_hash, raw_llm_json, masked, llm_domain_tag}
    # Optional human-in-the-loop corrections applied *after* LLM detection. When a
    # reviewer overrides a wrong domain, ``human_override`` is True and ``domain_tag``
    # holds the human-supplied label (the original LLM guess is kept in
    # ``evidence.llm_domain_tag``). ``human_notes`` carries free-text notes about the
    # data that flow into the Tab-CoT context bundles and Stream 3.
    human_override: bool = False
    human_notes: str = ""


class ContextBundle(BaseModel):
    """The per-signal LLM input bundle, produced by ``packer.py``."""

    model_config = _STRICT

    bundle_id: str  # == signal_id (one bundle per signal)
    signal: Signal
    lhs_profiles: dict  # {col: profiling_pack column profile} per LHS col
    rhs_profiles: dict  # {col: profiling_pack column profile} for RHS col(s)
    dataset_fingerprint: dict  # DomainFingerprint.model_dump()
    row_samples: list[RowSample]  # the 3+2+2 draw
    l0_rules_for_columns: list[dict]  # L0 catalog rules touching the same columns
    token_estimate: int  # packer's token count for budgeting/batching
    trimmed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Set only on enriched pass-2 bundles (counterexample count + support stats);
    # None on pass-1 bundles.
    violation_summary: dict | None = None


class TabCoTRow(BaseModel):
    """One row of the 8-step Tab-CoT reasoning table, produced by ``tabcot.py``."""

    model_config = _STRICT

    step: int  # 1..8
    sub_question: str  # the fixed question text for this step
    process: str  # LLM's "Process" cell (free-text reasoning)
    conclusion: dict  # structured cell, per step (loose by design):
    #  1 {domain_tag, confidence}
    #  2 {plausible: "yes"|"no"|"uncertain", holds_only_vacuously: bool, reason}
    #  3 {causal_direction: "causal"|"spurious"|"shared_cause",
    #     spurious_reason: "none"|"constant_column"|"reverse_causal"|"sampling",
    #     explanation}
    #  4 {violation_type, example_scenario}
    #  5 {formal_predicate}
    #  6 {range_assessment,
    #     corrected_range_if_needed: null | {low, high, low_kind, high_kind}}
    #  7 {exception_list: [str]}
    #  8 {rule_type, validity_confidence, formalization_confidence,
    #     monitoring_utility, interestingness}


class TabCoTResult(BaseModel):
    """One parsed Tab-CoT run for a bundle: the 8 rows plus the fields read from them."""

    model_config = _STRICT

    bundle_id: str
    run_index: int  # 0..n_self_consistency-1
    rows: list[TabCoTRow]  # exactly 8 on success
    parsing_failure: bool  # True if JSON+regex fallback both degraded
    raw_text: str  # the raw LLM completion (provenance)
    reasoning_mode: str  # "on" | "off" — which mode produced this run
    formal_predicate: str = ""
    rule_type: str = ""
    confidence_self: float = 0.0
    validity_confidence: float = 0.0
    formalization_confidence: float = 0.0
    monitoring_utility: float = 0.0
    interestingness: float = 0.0
    causal_direction: str = ""
    violation_type: str = ""
    range_assessment: dict = Field(default_factory=dict)
    crosscheck_reused: bool = False
    notes: list[str] = Field(default_factory=list)
    # Step-9 review judgment (per run; aggregated into consensus by consistency.py)
    validity: str = "uncertain"  # "valid" | "invalid" | "uncertain"
    utility: str = "none"  # "high" | "medium" | "none"
    vacuity: str = "fires_normally"  # "fires_normally" | "vacuous_in_snapshot" | "tautological"
    correction: dict = Field(default_factory=dict)  # {needed, formal_predicate, natural_language, corrected_range}

    @model_validator(mode="after")
    def _check_row_count(self) -> TabCoTResult:
        # A clean parse must yield exactly the 8 fixed steps. A garbled table is
        # stored with parsing_failure=True (provenance must capture failures,
        # since not every model produces a clean table), so the count is only
        # enforced when parsing_failure is False.
        if not self.parsing_failure and len(self.rows) != 8:
            raise ValueError(f"TabCoTResult with parsing_failure=False must have exactly 8 rows, got {len(self.rows)}")
        return self


class Level2Rule(BaseModel):
    """One ranked output rule, produced by ``typing.py``."""

    model_config = _STRICT

    rule_id: str  # e.g. "R-L2-stroke-001"
    signal_source: str  # originating Signal.signal_type ("AFD","RANGE",...)
    l1_rule_id: str | None  # set when the signal came from L1
    l0_rule_id: str | None  # set when the signal came from L0
    tab_cot_reasoning_ref: str  # relative path "07_l2_tab_cot/<bundle_id>.json"
    confidence_score: float  # self-consistency (0..1), from consistency.py
    interestingness_score: float  # DPP marginal gain (0..1), from dpp.py
    final_score: float  # alpha*conf + beta*interest
    rank_score: float  # final_score * (1 - l0_redundancy)
    rule_type: Literal["HARD_CONSTRAINT", "SOFT_EXPECTATION", "DOMAIN_ANOMALY_FLAG", "CONJECTURED"]
    formal_predicate: str  # executable SQL/Python assertion (Tab-CoT step 5)
    natural_language: str  # human-readable rule statement
    domain_inferred: str  # DomainFingerprint.domain_tag
    domain_confidence: float
    generating_model: str  # oracle model id (Level2Config.oracle_model)
    n_runs: int  # == Level2Config.n_self_consistency
    structural_agreement_rate: float  # categorical-field agreement (0..1), from consistency.py
    l0_audit_correction: dict | None  # {column, observed_range, corrected_range} or None
    table: str
    columns: list[str]
    family: str  # rule family ("FD-derived","RANGE","ORDERING",...)
    severity: Literal["ENFORCE", "MONITOR"] = "MONITOR"
    severity_reason: str = ""  # "" | "range_anomaly" | "conjectured"
    display_family: str = ""  # human-facing family; internal signal_source untouched
    measured_agreement_by_step: dict = Field(default_factory=dict)  # per-step agreement vector
    disagreement_axis: dict = Field(default_factory=dict)  # weakest step + two modal values
    grounded_confidence: float = 0.0  # confidence_score * causal_agreement, clipped [0,1]


@dataclass(frozen=True)
class Level2Config:
    """Every Level 2 setting, with the defaults the pipeline uses."""

    # --- model / sampling ---
    oracle_model: str = "Qwen/Qwen3.5-397B-A17B"  # builder oracle, gateway model id
    oracle_reasoning_mode: str = "auto"  # domain-inference call only; Tab-CoT calls set their own
    # Completion-token ceiling per oracle call. Keep it below the context window (262,144
    # tokens for Qwen3.5-397B-A17B) minus the prompt (about 12-15K tokens). The 8-step
    # Tab-CoT answer stops at the model's own stop token, far below the ceiling.
    oracle_max_tokens: int = 16_384
    n_self_consistency: int = 15  # N runs per ContextBundle
    temperature: float = 0.7
    # --- context packing ---
    token_budget_per_bundle: int = 2048
    batch_size: int = 12  # 8-16 bundles per API call
    domain_distinct_max: int = 20  # send all distinct values if distinct <= this
    # --- stratified sampler (3 + 2 + 2 = 7 rows) ---
    sample_modal: int = 3  # modal conformers (top-5 LHS combos)
    sample_residual: int = 2  # residual violators (genuine AFD exceptions)
    sample_boundary: int = 2  # boundary rows (rare LHS combos)
    boundary_lhs_max_freq: int = 3
    # --- self-consistency / typing thresholds ---
    embedding_model: str = "all-MiniLM-L6-v2"  # frozen ST model, shared with the scorer
    struct_agreement_min: int = 10  # >=10/15 categorical-field agreement
    causal_min_runs: int = 12  # causal=causal in >=12/15 -> Hard eligibility
    causal_agreement_min: float = 0.80  # field_agreement["causal_direction"] threshold for HARD gate
    conf_hard: float = 0.85
    conf_soft_low: float = 0.65
    conf_anomaly: float = 0.70
    interest_conjecture: float = 0.80  # high interest + low conf => conjectured
    # --- final-score weights (domain-adaptive; defaults here) ---
    alpha: float = 0.50  # confidence
    beta: float = 0.50  # interestingness
    # --- review-time adaptive evidence ---
    agreement_ambiguous_max: float = 0.75  # measured agreement below this triggers enriched bundle
    review_budget_trivial: int = 1000  # combined profile+sample limit for trivial rules
    review_budget_ambiguous: int = 2200  # combined profile+sample limit for ambiguous rules
    # --- engine second pass (opt-in, off by default) ---
    enable_second_pass: bool = False  # re-run ambiguous bundles with enriched context
    token_budget_ambiguous: int = 4096  # enriched bundle token budget (2x flat default)
    second_pass_agreement_max: float = 0.75  # per-step agreement below this triggers pass 2
    # --- adaptive self-consistency early stopping ---
    sc_min_runs: int = 4  # initial draw (k0) before convergence check begins
    sc_stable_window: int = 3  # consecutive stable-modal runs required to stop early
    # --- review mode ---
    review_mode: str = "merged"  # "merged" = consensus from TaB-CoT runs; "standalone" = per-rule LLM call
    # --- n-sampling collapse ---
    gateway_supports_n: bool = False  # True -> use complete_n for sc draws (one HTTP round-trip per chunk)
    # --- budget guard ---
    max_signals: int = 200  # cap signals processed per run (cost guard)
    time_budget_s: int = 0  # soft wall-clock budget for the whole stage; 0 = no limit
    # --- execution ---
    # Worker threads for the Tab-CoT self-consistency loop, the LLM-bound bottleneck.
    # 1 runs everything in order, which strict replay needs: concurrent runs race the
    # recorded-LLM fixture and the shared l0_crosscheck_cache. >1 fans bundles out across
    # threads; results are re-sorted into bundle order before DPP, so the candidate order
    # does not depend on which thread finishes first.
    max_workers: int = 1


@runtime_checkable
class LLMAdapter(Protocol):
    """The injected-client protocol the Level 2 engine calls."""

    def complete(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        reasoning: str,  # "on" | "off" | "auto"
        max_tokens: int,
    ) -> str:
        """Return the raw completion text.

        Implementations must have no side effects on the engine (no global state), so
        the engine stays deterministic given a fixed response set.
        """
        ...

    def complete_n(
        self,
        prompt: str,
        *,
        n: int,
        model: str,
        temperature: float,
        reasoning: str,
        max_tokens: int,
    ) -> list[str]:
        """Return n completion texts. Default: n sequential complete() calls.

        Override in gateways that support the ``n`` sampling parameter to collapse
        n round-trips into one.
        """
        ...


class RecordedLLMAdapter:
    """Deterministic replay/record adapter keyed by a canonical prompt hash.

    The replay key intentionally excludes temperature so a fixed prompt/model/
    reasoning tuple maps to a stable fixture file. It is the determinism harness
    (record, or strict replay). Files may contain either a single ``completion``
    payload or a ``responses`` sequence, which is replayed by per-key call index.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        inner: LLMAdapter | None = None,
        strict: bool = True,
        run_dir: Path | None = None,
    ):
        """Create the adapter.

        Args:
            cache_dir: Folder of recorded fixtures, one JSON file per prompt key.
            inner: Adapter to call on a replay miss when ``strict`` is False.
            strict: Raise on a replay miss instead of calling ``inner``.
            run_dir: Run folder whose ``07_l2_tab_cot`` records also serve as fixtures.
        """
        self._cache_dir = Path(cache_dir)
        self._inner = inner
        self._strict = strict
        self._run_dir = Path(run_dir) if run_dir is not None else None
        self._call_index: dict[str, int] = {}
        self.calls: list[dict[str, object]] = []
        self._tabcot_records: dict[tuple[str, str], dict] | None = None

    @staticmethod
    def _canonicalize_prompt(prompt: str) -> str:
        lines = [line.rstrip() for line in str(prompt).replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        return "\n".join(lines).strip()

    @staticmethod
    def _key(prompt: str, model: str, temperature: float, reasoning: str) -> str:
        del temperature
        canonical_prompt = RecordedLLMAdapter._canonicalize_prompt(prompt)
        h = hashlib.sha256(f"{canonical_prompt}|{model}|{reasoning}".encode()).hexdigest()
        return h[:24]

    def _path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def complete(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        reasoning: str,
        max_tokens: int,
    ) -> str:
        """Replay the recorded completion for this prompt, or record a new one from ``inner``."""
        key = self._key(prompt, model, temperature, reasoning)
        self.calls.append(
            {
                "key": key,
                "model": model,
                "reasoning": reasoning,
                "prompt": self._canonicalize_prompt(prompt),
            }
        )

        record = self._load_record(key, prompt, model, reasoning, temperature)
        call_index = self._call_index.get(key, 0)
        replay = self._response_for_call(record, call_index)
        if replay is not None:
            self._call_index[key] = call_index + 1
            return replay

        # cache miss
        if self._strict or self._inner is None:
            raise KeyError(
                "RecordedLLMAdapter replay miss for key "
                f"{key}. Expected fixture at {self._path(key)} or matching 07_l2_tab_cot cache; "
                "re-capture fixtures before running strict replay."
            )

        completion = self._inner.complete(
            prompt,
            model=model,
            temperature=temperature,
            reasoning=reasoning,
            max_tokens=max_tokens,
        )
        self._call_index[key] = call_index + 1
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        payload = record if isinstance(record, dict) else {}
        responses = list(payload.get("responses") or [])
        responses.append({"call_index": call_index, "completion": completion})
        payload.update(
            {
                "key": key,
                "prompt": self._canonicalize_prompt(prompt),
                "model": model,
                "reasoning": reasoning,
                "responses": responses,
            }
        )
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        return completion

    def complete_n(
        self,
        prompt: str,
        *,
        n: int,
        model: str,
        temperature: float,
        reasoning: str,
        max_tokens: int,
    ) -> list[str]:
        """Return n completions by issuing n sequential ``complete`` calls.

        This matches the per-call path byte for byte, so one set of recorded fixtures
        serves both paths.
        """
        return [
            self.complete(prompt, model=model, temperature=temperature, reasoning=reasoning, max_tokens=max_tokens)
            for _ in range(n)
        ]

    def _load_record(
        self,
        key: str,
        prompt: str,
        model: str,
        reasoning: str,
        temperature: float,
    ) -> dict | None:
        path = self._path(key)
        if path.exists():
            return json.loads(path.read_text())

        tabcot = self._tabcot_records_by_key(model)
        record = tabcot.get((key, reasoning))
        if record is not None:
            return record

        return {
            "key": key,
            "prompt": self._canonicalize_prompt(prompt),
            "model": model,
            "reasoning": reasoning,
            "temperature": temperature,
            "responses": [],
        }

    @staticmethod
    def _response_for_call(record: dict | None, call_index: int) -> str | None:
        if not isinstance(record, dict):
            return None
        if "completion" in record:
            return str(record.get("completion") or "") if call_index == 0 else None
        responses = list(record.get("responses") or [])
        if call_index >= len(responses):
            return None
        entry = responses[call_index]
        if isinstance(entry, dict):
            return str(entry.get("completion") or "")
        return str(entry or "")

    def _tabcot_records_by_key(self, model: str) -> dict[tuple[str, str], dict]:
        if self._tabcot_records is not None:
            return self._tabcot_records
        self._tabcot_records = {}
        if self._run_dir is None:
            return self._tabcot_records

        bundles_path = self._run_dir / ARTEFACT_CONTEXT_BUNDLES
        tabcot_dir = self._run_dir / ARTEFACT_TAB_COT_DIR
        if not bundles_path.exists() or not tabcot_dir.exists():
            return self._tabcot_records

        from verity_builder.level2.tabcot import build_tabcot_prompt, parse_tabcot

        payload = json.loads(bundles_path.read_text())
        raw_bundles = list(payload.get("bundles") or [])
        bundles = [ContextBundle.model_validate(bundle) for bundle in raw_bundles]
        l0_crosscheck_cache: dict[tuple[str, str], dict] = {}

        for bundle in bundles:
            cache_path = tabcot_dir / f"{bundle.bundle_id}.json"
            if not cache_path.exists():
                continue
            entries = json.loads(cache_path.read_text())
            variant: Literal["fd", "l0"] = "l0" if bundle.signal.source == "L0" else "fd"
            cache_key = (bundle.signal.table, bundle.signal.rhs or "")
            by_reasoning: dict[tuple[str, str], list[str]] = {}

            for run_index in sorted(entries, key=lambda value: int(value)):
                entry = entries[run_index]
                if not isinstance(entry, dict) or "raw" not in entry:
                    continue
                reasoning_mode = str(entry.get("reasoning_mode") or "off")
                prompt = build_tabcot_prompt(bundle, variant=variant, l0_crosscheck_cache=l0_crosscheck_cache)
                prompt_key = self._key(prompt, model, 0.0, reasoning_mode)
                by_reasoning.setdefault((prompt_key, reasoning_mode), []).append(str(entry.get("raw") or ""))

                if variant == "l0":
                    parsed = entry.get("parsed")
                    if isinstance(parsed, dict):
                        assessment = dict(parsed.get("range_assessment") or {})
                    else:
                        assessment = dict(parse_tabcot(str(entry.get("raw") or "")).range_assessment or {})
                    if assessment.get("range_assessment"):
                        l0_crosscheck_cache.setdefault(cache_key, assessment)

            for (prompt_key, reasoning_mode), responses in by_reasoning.items():
                self._tabcot_records[(prompt_key, reasoning_mode)] = {
                    "key": prompt_key,
                    "model": model,
                    "reasoning": reasoning_mode,
                    "responses": [
                        {"call_index": index, "completion": response} for index, response in enumerate(responses)
                    ],
                }

        return self._tabcot_records


# Artefact filenames Level 2 writes. Centralised
# here so the other modules reference a single source of truth, not string literals.
ARTEFACT_CONTEXT_BUNDLES = "07_l2_context_bundles.json"
ARTEFACT_TAB_COT_DIR = "07_l2_tab_cot"  # <bundle_id>.json per bundle
ARTEFACT_RULE_CATALOG_L2 = "07_rule_catalog_L2.json"
ARTEFACT_RULE_CATALOG_L2_CONJECTURED = "07_rule_catalog_L2_conjectured.json"
ARTEFACT_L2_META = "07_l2_meta.json"
# Written by stage 6 (verity_web/pipeline.py) from the list level2/review.py builds,
# not by the deterministic synthesize_level2 pipeline. Holds the LLM-audited,
# corrected, logic-flagged human-review list.
ARTEFACT_L2_HUMAN_REVIEW = "07_l2_human_review.json"
# Written when the reviewer seals the pack (verity_web/seal.py): the
# final human-approved, sealed rule pack. The execution engine looks up these
# rule_ids for violation-labelling when the file is present.
ARTEFACT_L2_SEALED_PACK = "07_l2_sealed_rule_pack.json"
# Written on seal alongside the sealed pack: cross-run verdict memory keyed by
# stable rule signature (table, columns, family, trivial_reason). Never deleted —
# only the entries dict is cleared when the human chooses "Clear review memory".
ARTEFACT_L2_REVIEW_MEMORY = "l2_review_memory.json"
ARTEFACT_STREAMS = ("06_stream1.json", "06_stream2.json", "06_stream3.json")


__all__ = [
    "ARTEFACT_CONTEXT_BUNDLES",
    "ARTEFACT_L2_HUMAN_REVIEW",
    "ARTEFACT_L2_META",
    "ARTEFACT_L2_REVIEW_MEMORY",
    "ARTEFACT_L2_SEALED_PACK",
    "ARTEFACT_RULE_CATALOG_L2",
    "ARTEFACT_RULE_CATALOG_L2_CONJECTURED",
    "ARTEFACT_STREAMS",
    "ARTEFACT_TAB_COT_DIR",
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
]
