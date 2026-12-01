# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Evaluation corpus and rule-flow counts.

Outputs:
    run_inventory.csv    every run found, and whether it is in the analysis
    corpus.csv           Table 2: tables, rows, columns, candidates, sealed per run
    rule_flow.csv        per-run counts, including duplicates and subsumed variants collapsed
    stale_verdicts.csv   execution reports holding verdicts for rules not in the sealed pack
"""

from __future__ import annotations

import common
import numpy as np
import pandas as pd


def corpus_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Table 2: one row per run, plus a total row."""
    ready = runs[runs["in_analysis"]]
    corpus = pd.DataFrame(
        {
            "Dataset": ready["short"],
            "Domain": ready["domain"],
            "Tables": ready["n_tables"],
            "Rows": ready["n_rows"],
            "Cols": ready["n_cols"],
            "L0": ready["n_l0"].astype("Int64"),
            "Candidates": ready["n_candidates"].astype("Int64"),
            "Sealed": ready["n_sealed"].astype("Int64"),
        }
    ).sort_values("Candidates", ascending=False)
    corpus["Seal rate"] = corpus["Sealed"] / corpus["Candidates"]
    total = {
        "Dataset": "Total",
        "Domain": "--",
        **{c: corpus[c].sum() for c in ("Tables", "Rows", "Cols", "L0", "Candidates", "Sealed")},
    }
    total["Seal rate"] = total["Sealed"] / total["Candidates"]
    return pd.concat([corpus, pd.DataFrame([total])], ignore_index=True)


def rule_flow(runs: pd.DataFrame) -> pd.DataFrame:
    """Per-run counts from mined signals to sealed rules, plus a total row."""
    labels = common.short_labels(runs)
    rows = []
    for run_id in common.analysis_runs(runs):
        meta = common.load_meta(run_id)
        cand = common.load_candidates(run_id)
        sealed = common.load_sealed(run_id)
        viol = common.load_violations(run_id)
        conj = common.read_json(common.run_dir(run_id) / common.F_L2_CONJ) or {}
        l2 = common.read_json(common.run_dir(run_id) / common.F_L2) or {}
        rows.append(
            {
                "run_id": run_id,
                "dataset": labels[run_id],
                "L0 candidates": len(common.load_l0_catalog(run_id).get("rules", [])),
                "Signals into L2": meta.get("n_signals_in"),
                "Signals dropped": meta.get("n_signals_dropped"),
                "L2 primary": sum(len(v) for v in (l2.get("tiers") or {}).values()),
                "L2 conjectured": len(conj.get("rules", [])) if isinstance(conj, dict) else 0,
                "Review list": len(cand),
                "Collapsed duplicate or subsumed": int((cand["is_duplicate"] | cand["is_subsumed"]).sum()),
                "Sealed": sealed.get("n_rules", 0),
                "Human-added": int((pd.Series([r.get("source") for r in sealed.get("rules", [])]) == "added").sum()),
                "Executable": int((viol["status"] != "NOT_EXECUTABLE").sum()) if len(viol) else np.nan,
                "Verdicts on file": len(viol),
            }
        )
    flow = pd.DataFrame(rows)
    total = {"run_id": "", "dataset": "Total", **flow.drop(columns=["run_id", "dataset"]).sum().to_dict()}
    return pd.concat([flow, pd.DataFrame([total])], ignore_index=True)


def stale_verdicts(runs: pd.DataFrame) -> pd.DataFrame:
    """Execution reports that do not match their sealed pack."""
    labels = common.short_labels(runs)
    rows = []
    for run_id in common.analysis_runs(runs):
        sealed_ids = {r["rule_id"] for r in common.load_sealed(run_id).get("rules", [])}
        viol = common.load_violations(run_id)
        if not len(viol):
            continue
        extra = set(viol["rule_id"]) - sealed_ids
        missing = sealed_ids - set(viol["rule_id"])
        if extra or missing:
            rows.append(
                {
                    "dataset": labels[run_id],
                    "sealed rules": len(sealed_ids),
                    "verdicts": len(viol),
                    "verdicts for superseded rules": len(extra),
                    "sealed rules never executed": len(missing),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["dataset", "sealed rules", "verdicts", "verdicts for superseded rules", "sealed rules never executed"],
    )


def main() -> None:
    """Parse arguments and write the output files."""
    args = common.base_parser(__doc__.splitlines()[0]).parse_args()  # pyright: ignore[reportOptionalMemberAccess]
    common.configure(args.runs, run_ids_file=args.run_ids)
    runs = common.discover_runs()
    common.write_csv(runs, args.out, "run_inventory")
    common.write_csv(corpus_table(runs), args.out, "corpus")
    common.write_csv(rule_flow(runs), args.out, "rule_flow")
    common.write_csv(stale_verdicts(runs), args.out, "stale_verdicts")


if __name__ == "__main__":
    main()
