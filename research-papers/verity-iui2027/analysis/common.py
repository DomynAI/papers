# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Shared loaders and helpers for the analysis scripts.

Every function reads artefacts that the pipeline already wrote into run
directories. Nothing here calls an LLM or reruns a pipeline stage. The only
computation is offline predicate execution, which runs the shipped rule engine
on tables stored in each run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

# The scripts import the shipped engine, so put the repository root on the path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verity_builder.execution.engine import execute_rule  # noqa: E402  needs the path set above
from verity_builder.execution.executors._common import ExecContext, q  # noqa: E402
from verity_builder.execution.tables import load_ingest_maps, materialize_with_row_id  # noqa: E402

# Artefact file names, in pipeline order.
F_INGEST = "00_ingest_report.json"
F_L0 = "04_rule_catalog_L0.json"
F_BUNDLES = "07_l2_context_bundles.json"
F_L2 = "07_rule_catalog_L2.json"
F_L2_CONJ = "07_rule_catalog_L2_conjectured.json"
F_REVIEW = "07_l2_human_review.json"
F_SEALED = "07_l2_sealed_rule_pack.json"
F_META = "07_l2_meta.json"
F_VIOLATIONS = "08_violation_report.json"

# The eight steps of the L2 audit protocol, in order.
AUDIT_STEPS = {
    1: "Domain identification",
    2: "Plausibility & vacuity",
    3: "Causal direction",
    4: "Violation semantics",
    5: "Rule formalization",
    6: "L0 cross-check",
    7: "Edge cases",
    8: "Verdict",
}

# Stored lane ids and the names the interface and the paper use for them.
LANE_LABEL = {
    "CONFIRMED": "Higher support",
    "NEEDS_JUDGMENT": "Needs judgment",
    "SUPPRESSED": "Deferred",
}
LANES = list(LANE_LABEL.values())

# Short dataset names used in the paper's tables. A dagger marks multi-table corpora.
SHORT_LABEL = {
    "adult": "Adult",
    "finance_crypto_daily": "Crypto",
    "finch_dq_clean": "Finch†",
    "flock_demo_defense_section1": "ISR",
    "government_repos_latest": "Gov. repos",
    "h_and_m": "H&M†",
    "healthcare-dataset-stroke-data": "Stroke",
    "logistics_data_5k": "Logistics",
    "clinical_quad_manufacturing_train": "Clinical mfg",
    "demos_retail_cust_purchases": "Retail",
    "healthcare_dataset": "Healthcare",
    "WHO_domestic_heath_expenditure": "WHO health",
}

# Rule families grouped as in the paper: column-level, relational, ordering.
FAMILY_GROUP = {
    "COMPLETENESS": "Column-level",
    "RANGE": "Column-level",
    "RANGE_AUDIT": "Column-level",
    "FORMAT": "Column-level",
    "UNIQUENESS": "Column-level",
    "CARDINALITY": "Column-level",
    "FD": "Relational",
    "AFD": "Relational",
    "PFD": "Relational",
    "CFD": "Relational",
    "DC": "Relational",
    "IND": "Relational",
    "REFERENTIAL": "Relational",
    "ORDERING": "Ordering/temporal",
}

# Dataset -> folder of the LLM-only baseline's output over the same tables.
LLM_ONLY_FOLDER = {
    "healthcare-dataset-stroke-data": "Artefacts_agentic_stroke_dataset",
    "logistics_data_5k": "Artefacts_agentic_Defense Logistics Simulation Suite",
    "finance_crypto_daily": "Artefacts_agentic_finance_crypto",
    "finch_dq_clean": "Artefacts_agentic_finch",
    "flock_demo_defense_section1": "Artefacts_agentic_flock-demo-defense-isr-sections",
    "government_repos_latest": "Artefacts_agentic_government_repos_latest",
    "h_and_m": "Artefacts_agentic_handm",
}

# The LLM-only baseline names some rule classes differently.
LLM_ONLY_CLASS_TO_FAMILY = {
    "NULL_COMPLETENESS": "COMPLETENESS",
    "RANGE_DOMAIN": "RANGE",
    "FORMAT_PATTERN": "FORMAT",
    "FUNCTIONAL_DEPENDENCY": "FD",
}

# Set by configure() from the command line.
RUNS_DIR = Path("runs")
LLM_ONLY_DIR: Path | None = None
RUN_IDS: list[str] | None = None


def base_parser(description: str) -> argparse.ArgumentParser:
    """Command-line options every script shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--runs", type=Path, required=True, help="Folder holding one directory per run")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the output CSV files")
    parser.add_argument(
        "--run-ids",
        type=Path,
        help="Text file with one run id per line. Only these runs enter the analysis. "
        "Without it, every complete run in --runs is used.",
    )
    return parser


def configure(runs_dir: Path, llm_only_dir: Path | None = None, run_ids_file: Path | None = None) -> None:
    """Point the loaders at a runs folder, the LLM-only outputs and an optional run list."""
    global RUNS_DIR, LLM_ONLY_DIR, RUN_IDS
    RUNS_DIR = Path(runs_dir).resolve()
    LLM_ONLY_DIR = Path(llm_only_dir).resolve() if llm_only_dir else None
    RUN_IDS = None
    if run_ids_file:
        RUN_IDS = [line.strip() for line in Path(run_ids_file).read_text().splitlines() if line.strip()]


def write_csv(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    """Write one result table as CSV and say where it went."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"wrote {path}")


def read_json(path: Path) -> Any:  # noqa: ANN401  parsed JSON has no fixed shape
    """Parsed JSON, or None when the file is missing or unreadable."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def run_dir(run_id: str) -> Path:
    """Directory of one run."""
    return RUNS_DIR / run_id


def display_name(ingest: dict) -> str:
    """Dataset name of a run.

    Multi-table uploads are named by the shared ``<db>__<table>`` prefix of
    their tables, because the upload file name is the same across them.
    """
    tables = ingest.get("tables") or []
    prefixes = {t["table_name"].split("__")[0] for t in tables if "__" in t["table_name"]}
    if len(prefixes) == 1:
        return prefixes.pop()
    if len(tables) > 1:
        return Path(ingest.get("original_filename", "?")).stem
    return tables[0]["table_name"] if tables else Path(ingest.get("original_filename", "?")).stem


def discover_runs() -> pd.DataFrame:
    """One row per run directory, with flags for which artefacts exist.

    A run is in the analysis when it has both a candidate list and a sealed
    pack, and it did not lose more than half of its signals before the L2 audit.
    """
    rows = []
    for path in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        ingest = read_json(path / F_INGEST)
        if ingest is None:
            continue
        meta = read_json(path / F_META) or {}
        review = read_json(path / F_REVIEW)
        sealed = read_json(path / F_SEALED)
        l0 = read_json(path / F_L0)
        tables = ingest.get("tables") or []
        n_in = meta.get("n_signals_in")
        n_dropped = meta.get("n_signals_dropped")
        rows.append(
            {
                "run_id": path.name,
                "dataset": display_name(ingest),
                "domain": meta.get("domain_inferred"),
                "n_tables": len(tables),
                "n_rows": sum(t.get("row_count", 0) for t in tables),
                "n_cols": sum(t.get("column_count", 0) for t in tables),
                "n_l0": len(l0.get("rules", [])) if l0 else None,
                "n_candidates": len(review.get("rules", [])) if review else None,
                "n_sealed": sealed.get("n_rules") if sealed else None,
                "has_review": review is not None,
                "has_sealed": sealed is not None,
                "signal_drop_rate": (n_dropped / n_in) if n_in else None,
            }
        )
    df = pd.DataFrame(rows)
    df["short"] = df["dataset"].map(SHORT_LABEL).fillna(df["dataset"])  # pyright: ignore[reportArgumentType]
    df["analysis_ready"] = df["has_review"] & df["has_sealed"]
    df["degraded"] = df["signal_drop_rate"].fillna(0) > 0.5
    df["in_analysis"] = df["analysis_ready"] & ~df["degraded"]
    if RUN_IDS is not None:
        incomplete = [r for r in RUN_IDS if r not in set(df.loc[df["in_analysis"], "run_id"])]
        if incomplete:
            print(f"warning: skipping listed runs that are missing or incomplete: {', '.join(incomplete)}")
        df["in_analysis"] = df["in_analysis"] & df["run_id"].isin(RUN_IDS)
    return df.sort_values(["analysis_ready", "dataset"], ascending=[False, True]).reset_index(drop=True)


def analysis_runs(runs: pd.DataFrame) -> list[str]:
    """Run ids used for every statistic."""
    return runs.loc[runs["in_analysis"], "run_id"].tolist()


def short_labels(runs: pd.DataFrame) -> dict[str, str]:
    """Run id -> short dataset name used in the paper's tables."""
    return dict(zip(runs["run_id"], runs["short"], strict=True))


@lru_cache(maxsize=64)
def load_ingest(run_id: str) -> dict:
    """The run's ingest report."""
    return read_json(run_dir(run_id) / F_INGEST) or {}


@lru_cache(maxsize=64)
def load_meta(run_id: str) -> dict:
    """The run's L2 metadata, including stage timings."""
    return read_json(run_dir(run_id) / F_META) or {}


@lru_cache(maxsize=64)
def load_sealed(run_id: str) -> dict:
    """The run's sealed rule pack."""
    return read_json(run_dir(run_id) / F_SEALED) or {}


@lru_cache(maxsize=64)
def load_l0_catalog(run_id: str) -> dict:
    """The run's L0 rule catalogue."""
    return read_json(run_dir(run_id) / F_L0) or {}


def load_candidates(run_id: str) -> pd.DataFrame:
    """Every candidate shown to the reviewer, joined to whether it was sealed.

    The candidate list does not store the decision. Joining it to the sealed
    pack on ``rule_id`` recovers it.
    """
    review = read_json(run_dir(run_id) / F_REVIEW)
    if review is None:
        return pd.DataFrame()
    sealed_rules = {r["rule_id"]: r for r in load_sealed(run_id).get("rules", [])}
    rows = []
    for r in review.get("rules", []):
        seal = sealed_rules.get(r["rule_id"])
        agree = r.get("agreement_by_step") or {}
        axis = r.get("disagreement_axis") or {}
        rows.append(
            {
                "run_id": run_id,
                "rule_id": r["rule_id"],
                "table": r.get("table"),
                "columns": tuple(r.get("columns") or []),
                "n_columns": len(r.get("columns") or []),
                "family": r.get("family"),
                "family_group": FAMILY_GROUP.get(r.get("family"), "Other"),
                "rule_type": r.get("rule_type"),
                "lane": r.get("lane"),
                # Stored as confidence_score; it measures agreement across repeated drafts.
                "stability_score": r.get("confidence_score"),
                "natural_language": r.get("natural_language"),
                "formal_predicate": r.get("formal_predicate"),
                "is_duplicate": bool(r.get("duplicate_of")),
                "is_subsumed": bool(r.get("subsumed_by")),
                "disagreement_step": axis.get("step"),
                "sealed": seal is not None,
                **{f"agree_step_{i}": agree.get(str(i)) for i in AUDIT_STEPS},
            }
        )
    df = pd.DataFrame(rows)
    df["lane_label"] = df["lane"].map(LANE_LABEL)  # pyright: ignore[reportArgumentType]
    return df


def load_all_candidates(runs: pd.DataFrame) -> pd.DataFrame:
    """Candidates of every analysis run, with the dataset's short name."""
    frames = [load_candidates(r) for r in analysis_runs(runs)]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    return df.merge(runs[["run_id", "dataset", "short"]], on="run_id", how="left")


def load_added_rules(run_id: str) -> pd.DataFrame:
    """Rules the reviewer wrote from scratch. They appear in the sealed pack only."""
    review = read_json(run_dir(run_id) / F_REVIEW) or {}
    candidate_ids = {r["rule_id"] for r in review.get("rules", [])}
    rows = [
        {"run_id": run_id, "rule_id": r["rule_id"]}
        for r in load_sealed(run_id).get("rules", [])
        if r["rule_id"] not in candidate_ids
    ]
    return pd.DataFrame(rows, columns=["run_id", "rule_id"])


def load_violations(run_id: str) -> pd.DataFrame:
    """Verdicts stored in the run's execution report."""
    report = read_json(run_dir(run_id) / F_VIOLATIONS) or {}
    if not report:
        return pd.DataFrame()
    df = pd.DataFrame(report.get("verdicts", []))
    df["run_id"] = run_id
    return df


def _l0_fd_index(run_id: str) -> dict[tuple, str]:
    """(sorted lhs, rhs) -> the L0 catalogue's predicate, for functional dependencies."""
    index = {}
    for rule in load_l0_catalog(run_id).get("rules", []):
        if rule.get("rule_family") != "FUNCTIONAL_DEPENDENCY":
            continue
        stat = (rule.get("evidence") or {}).get("statistic") or {}
        key = (tuple(sorted(stat.get("lhs") or [])), stat.get("rhs"))
        index.setdefault(key, rule.get("formal_predicate"))
    return index


def load_symbolic_signals(run_id: str) -> pd.DataFrame:
    """The symbolic-only stream: L0 and L1 signals before the L2 audit.

    Read from the context bundles, which hold the deduplicated signals the audit
    received. A union of the L0 catalogue and the L1 miner would count every L0
    functional dependency twice.

    Predicates are attached without any model call, in this order:
    1. a signal linked to an L0 rule takes that rule's predicate;
    2. a dependency is looked up in the L0 catalogue by (lhs, rhs), or else
       written in the catalogue's own ``FD({lhs} → rhs)`` notation;
    3. any other signal keeps the predicate form the miner emitted.
    """
    doc = read_json(run_dir(run_id) / F_BUNDLES)
    if doc is None:
        print(f"warning: {run_id} has no {F_BUNDLES}; its symbolic-only stream is empty")
        return pd.DataFrame(columns=SYMBOLIC_COLUMNS)
    catalog = {r["rule_id"]: r for r in load_l0_catalog(run_id).get("rules", [])}
    fd_index = _l0_fd_index(run_id)

    def predicate_for(sig: dict) -> tuple[str, str]:
        l0_id = sig.get("l0_rule_id")
        if l0_id and l0_id in catalog:
            return catalog[l0_id].get("formal_predicate") or "", "L0 catalogue"
        if sig.get("signal_type") in ("FD", "AFD", "PFD"):
            key = (tuple(sorted(sig.get("lhs") or [])), sig.get("rhs"))
            if key in fd_index:
                return fd_index[key], "L0 catalogue (lhs/rhs match)"
            lhs = ", ".join(sig.get("lhs") or [])
            return f"FD({{{lhs}}} → {sig.get('rhs')})", "rendered from the signal"
        preds = sig.get("predicates") or []
        if preds:
            return " AND ".join(preds), "miner's tuple-relational form"
        return "", "none emitted"

    rows = []
    for bundle in doc.get("bundles", []):
        sig = bundle.get("signal") or {}
        predicate, provenance = predicate_for(sig)
        columns = tuple(sig.get("columns") or [])
        family = sig.get("signal_type")
        rows.append(
            {
                "run_id": run_id,
                "rule_id": sig.get("signal_id"),
                "table": sig.get("table"),
                "columns": columns,
                "n_columns": len(columns),
                "family": family,
                "family_group": FAMILY_GROUP.get(family, "Other"),  # pyright: ignore[reportArgumentType, reportCallIssue]
                "rule_type": family,
                "natural_language": sig.get("signal_text") or "",
                "formal_predicate": predicate,
                "predicate_provenance": provenance,
                "support_rate": (sig.get("support") or {}).get("support_rate"),
            }
        )
    return pd.DataFrame(rows, columns=SYMBOLIC_COLUMNS)


SYMBOLIC_COLUMNS = [
    "run_id",
    "rule_id",
    "table",
    "columns",
    "n_columns",
    "family",
    "family_group",
    "rule_type",
    "natural_language",
    "formal_predicate",
    "predicate_provenance",
    "support_rate",
]


def has_llm_only_counterpart(run_id: str) -> bool:
    """Whether the LLM-only baseline was run on this run's tables."""
    return LLM_ONLY_FOLDER.get(display_name(load_ingest(run_id))) is not None


LLM_ONLY_COLUMNS = [
    "run_id",
    "rule_id",
    "table",
    "columns",
    "n_columns",
    "family",
    "family_group",
    "rule_type",
    "natural_language",
    "formal_predicate",
    "confidence",
    "status",
]


def _llm_only_table_resolver(run_id: str) -> Callable[[str], str | None]:
    """Map the baseline's table prefix onto this run's table id.

    Exact name first, then the suffix of a ``<db>__<table>`` name, then the only
    table of a single-table run.
    """
    tables = load_ingest(run_id).get("tables") or []
    by_name = {t["table_name"]: t["table_id"] for t in tables}
    by_suffix = {name.split("__")[-1].lower(): tid for name, tid in by_name.items()}
    only = tables[0]["table_id"] if len(tables) == 1 else None

    def resolve(prefix: str) -> str | None:
        if prefix in by_name:
            return by_name[prefix]
        if prefix.lower() in by_suffix:
            return by_suffix[prefix.lower()]
        return only

    return resolve


def load_llm_only_rules(run_id: str) -> pd.DataFrame:
    """The LLM-only baseline's final rule set for the same tables.

    The baseline rewrites one rules file per iteration. The newest file that is
    not the ``_init`` file is its final set.
    """
    folder = LLM_ONLY_FOLDER.get(display_name(load_ingest(run_id)))
    if folder is None or LLM_ONLY_DIR is None:
        return pd.DataFrame(columns=LLM_ONLY_COLUMNS)
    files = [
        p
        for p in sorted((LLM_ONLY_DIR / folder).glob("rules/descriptions/rules_*.json"))
        if not p.name.endswith("_init.json")
    ]
    if not files:
        return pd.DataFrame(columns=LLM_ONLY_COLUMNS)
    doc = read_json(files[-1]) or {}
    resolve = _llm_only_table_resolver(run_id)
    rows = []
    for rule in doc.get("rules", []):
        qualified = list(rule.get("columns") or [])
        bare = tuple(c.split(".", 1)[1] if "." in c else c for c in qualified)
        prefix = qualified[0].split(".")[0] if qualified and "." in qualified[0] else ""
        classes = rule.get("constraint_class") or []
        family = LLM_ONLY_CLASS_TO_FAMILY.get(classes[0], classes[0]) if classes else None
        logic = rule.get("logic") or {}
        rows.append(
            {
                "run_id": run_id,
                "rule_id": rule.get("rule_id"),
                "table": resolve(prefix),
                "columns": bare,
                "n_columns": len(bare),
                "family": family,
                "family_group": FAMILY_GROUP.get(family, "Other"),  # pyright: ignore[reportArgumentType, reportCallIssue]
                "rule_type": rule.get("rule_type"),
                "natural_language": rule.get("rule_name") or logic.get("intent") or "",
                "formal_predicate": rule.get("formal_predicate") or "",
                # Reported by the generator itself, with no measured basis.
                "confidence": rule.get("confidence"),
                "status": rule.get("status"),
            }
        )
    return pd.DataFrame(rows, columns=LLM_ONLY_COLUMNS)


def load_artifact_registry(db_path: Path) -> pd.DataFrame:
    """The append-only artefact registry: one row per stored stage output."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        df = pd.read_sql_query("SELECT * FROM artifact", con)
    df["created_at"] = pd.to_datetime(df["created_at"], format="mixed")
    return df


class RuleRunner:
    """A DuckDB session over one run's stored tables, for executing predicates.

    The tables are copied with a positional ``row_id`` into ``work_dir``, which
    is deleted on exit. The run directory itself is only read.
    """

    def __init__(self, run_id: str, work_dir: Path, sample_n: int = 5, memory_limit: str = "4GB"):
        """Remember the run and where to put temporary table copies."""
        self.run_id = run_id
        self.work = Path(work_dir) / run_id
        self.sample_n = sample_n
        self.memory_limit = memory_limit
        self._conn = None
        self.ctx = None

    def __enter__(self) -> RuleRunner:
        """Copy the run's tables and open a DuckDB session over them."""
        shutil.rmtree(self.work, ignore_errors=True)
        paths = materialize_with_row_id(run_dir(self.run_id), self.work)
        name_to_id, id_to_name, known = load_ingest_maps(run_dir(self.run_id))
        self._conn = duckdb.connect(":memory:")
        self._conn.execute("SET threads=2")
        self._conn.execute(f"SET memory_limit='{self.memory_limit}'")
        views = {}
        for table_id, path in paths.items():
            view = f"tbl_{table_id}".replace("-", "_")
            self._conn.execute(f"CREATE VIEW {q(view)} AS SELECT * FROM read_parquet('{Path(path).as_posix()}')")
            views[table_id] = q(view)
        self.ctx = ExecContext(
            conn=self._conn,
            paths=paths,
            name_to_id=name_to_id,
            id_to_name=id_to_name,
            known_tables=known,
            views=views,
            sample_n=self.sample_n,
        )
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the session and delete the temporary table copies."""
        if self._conn is not None:
            self._conn.close()
        shutil.rmtree(self.work, ignore_errors=True)
        if self.work.parent.exists() and not any(self.work.parent.iterdir()):
            self.work.parent.rmdir()

    def execute(self, rules: list[dict]) -> pd.DataFrame:
        """Run each rule through the shipped engine and return one verdict per rule."""
        rows = [execute_rule(rule, cast("ExecContext", self.ctx)).model_dump() for rule in rules]
        df = pd.DataFrame(rows)
        df["run_id"] = self.run_id
        return df


def rules_from_frame(frame: pd.DataFrame) -> list[dict]:
    """Rows of a candidate frame as the dicts the rule engine expects."""
    return [
        {
            "rule_id": r.rule_id,
            "table": r.table,
            "columns": list(r.columns),
            "rule_type": r.rule_type,
            "formal_predicate": r.formal_predicate,
            "natural_language": r.natural_language,
        }
        for r in cast("Iterable[Any]", frame.itertuples())
    ]


def classify_outcome(row: pd.Series) -> str:
    """Collapse an engine verdict into the categories the paper reports."""
    if row["status"] == "NOT_EXECUTABLE":
        return "not executable"
    if row["status"] == "ERROR":
        return "execution error"
    if row.get("n_violations", 0) > 0:  # pyright: ignore[reportOptionalOperand]
        return "fires on clean table"
    return "executes, flags nothing"


def _bin_index(scores: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    return bins, np.clip(np.digitize(scores, bins[1:-1], right=False), 0, n_bins - 1)


def _clean(scores: pd.Series, labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    ok = ~np.isnan(s)
    return s[ok], y[ok]


def expected_calibration_error(scores: pd.Series, labels: pd.Series, n_bins: int = 10) -> float:
    """Candidate-weighted gap between mean score and seal rate over equal-width bins."""
    s, y = _clean(scores, labels)
    if len(s) == 0:
        return float("nan")
    _, idx = _bin_index(s, n_bins)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - s[mask].mean())
    return float(ece)


def reliability_bins(scores: pd.Series, labels: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """Per bin: population, mean score and observed seal rate."""
    s, y = _clean(scores, labels)
    bins, idx = _bin_index(s, n_bins)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append(
            {
                "bin_lo": bins[b],
                "bin_hi": bins[b + 1],
                "n": int(mask.sum()),
                "mean_stability": float(s[mask].mean()) if mask.any() else np.nan,
                "seal_rate": float(y[mask].mean()) if mask.any() else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["absolute_gap"] = (out["seal_rate"] - out["mean_stability"]).abs()
    return out
