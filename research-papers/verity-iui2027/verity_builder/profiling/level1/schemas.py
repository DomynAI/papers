# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 1 — config surface and the single rule shape every family returns.

`Level1Config` collects every Level 1 threshold in one dataclass so the UI and
tests can reproduce paper sweeps.

`Level1Rule` is the *single* pydantic shape every family returns before
filtering. filters.py fills `predicate_repr` / `nl_description` and runs the
five filters; the package entry point maps the survivors into the
`relationships` sub-tree.
The model is plain JSON-serialisable so it drops straight into
`01_profiling_pack.json`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

# All five families. Used as the default for Level1Config.enabled_families and
# to validate the `family` discriminator on Level1Rule.
ALL_FAMILIES: frozenset[str] = frozenset({"FD", "AFD", "PFD", "DC", "CFD"})


@dataclass
class Level1Config:
    """Every Level 1 threshold in one place."""

    afd_epsilon: float = 0.03  # g1 threshold band centre (usual range 0.01-0.05)
    tale_top_k: int = 50  # TALE-Opt top-k AFDs
    pfd_per_value_min: float = 0.95  # PFD PerValue threshold (= 1 - 0.05)
    dc_g1_max: float = 0.03  # approximate DC violation ceiling
    dc_max_predicates: int = 3
    cfd_unconditional_min: float = 0.02  # AFD must be this dirty unconditionally …
    cfd_slice_max: float = 0.005  # … and this clean within a slice, to emit a CFD
    cfd_max_cardinality: int = 20  # categorical columns eligible as slice conditions
    support_min: float = 0.98  # Filter 3 retention threshold
    max_lhs_arity: int = 3  # cap LHS size across families for interpretability
    time_budget_s: int = 480  # soft wall-clock budget (target 2-8 min)
    # Pyro-specific guards: column count cap (exponential lattice complexity) and
    # a per-run hard time limit enforced via a thread timeout + native option.
    afd_max_cols: int = 25  # skip Pyro if eligible columns exceed this
    afd_time_limit_s: int = 60  # hard per-run wall-clock limit for Pyro (seconds)
    # Per-algorithm thread cap for HyFD and Pyro (the two families that expose
    # a `threads` option). None = Desbordante default (all cores). Set to 1
    # when running multiple experiments in parallel to avoid CPU oversubscription.
    threads: int | None = None

    # Which families run. Default: all five. UI/tests can run a subset.
    enabled_families: set[str] = field(default_factory=lambda: set(ALL_FAMILIES))

    def as_dict(self) -> dict:
        """JSON-serialisable echo of this config for `level1_meta.config`.

        `enabled_families` is a set; emit it as a sorted list so the meta block
        is byte-stable across runs.
        """
        return {
            "afd_epsilon": self.afd_epsilon,
            "tale_top_k": self.tale_top_k,
            "pfd_per_value_min": self.pfd_per_value_min,
            "dc_g1_max": self.dc_g1_max,
            "dc_max_predicates": self.dc_max_predicates,
            "cfd_unconditional_min": self.cfd_unconditional_min,
            "cfd_slice_max": self.cfd_slice_max,
            "cfd_max_cardinality": self.cfd_max_cardinality,
            "support_min": self.support_min,
            "max_lhs_arity": self.max_lhs_arity,
            "time_budget_s": self.time_budget_s,
            "afd_max_cols": self.afd_max_cols,
            "afd_time_limit_s": self.afd_time_limit_s,
            "threads": self.threads,
            "enabled_families": sorted(self.enabled_families),
        }


class RuleCondition(BaseModel):
    """A CFD slice condition (`column = value`), else absent on the rule."""

    column: str
    op: Literal["="] = "="
    value: str


class RuleProvenance(BaseModel):
    """Seed and pipeline version that produced a Level 1 rule."""

    seed: int
    version: str


class Level1Rule(BaseModel):
    """The single shape every Level 1 family returns before filtering.

    `predicate_repr` and `nl_description` are left empty by the family modules
    and filled by the dual-representation pass in filters.py.
    """

    family: Literal["FD", "AFD", "PFD", "DC", "CFD"]
    algorithm: str  # "HyFD" | "Pyro" | "PFDTane" | "FastADC" | …
    lhs: list[str] = Field(default_factory=list)  # determinant columns ([] for pure DC)
    rhs: str | None = None  # dependent column (None for DC)
    predicates: list[str] = Field(default_factory=list)  # DC/CFD atoms ([] for plain FD)
    condition: RuleCondition | None = None  # CFD slice condition, else None
    metric: str  # "g1" | "per_value" | "exact" | "mu_plus"
    metric_value: float = 0.0
    support_rate: float = 0.0  # fraction of rows satisfying the rule (Filter 3)
    n_groups: int = 0  # LHS-group count (0 if N/A)
    conflicting_groups: int = 0  # groups with >1 RHS value (0 if N/A)
    predicate_repr: str = ""  # formal SQL/DSL form (filled by filters.py)
    nl_description: str = ""  # natural language (filled by filters.py)
    provenance: RuleProvenance
    trivial_reason: str = ""  # "" | "constant_rhs" | "constant_lhs"
    suppressed: bool = False  # True → SUPPRESSED lane; excluded from oracle
    subsumed_by: str = ""  # canonical key of minimal LHS rule that dominates this superset
    reciprocal_of: str = ""  # canonical key of the kept direction (mirror only)
    bijection_note: str = ""  # set on KEPT direction: "A and B are 1:1 (bijective)"

    def to_json_dict(self) -> dict:
        """Plain dict for embedding in `01_profiling_pack.json`."""
        return self.model_dump(mode="json")
