# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Local preview coverage: run every candidate predicate through the shipped rule engine.

Outputs:
    candidate_execution.csv   one engine verdict per candidate (streams.py reuses it)
    preview_coverage.csv      Table 4: share of candidates the engine can preview
    executor_outcomes.csv     Table 20: pass, fail and unsupported counts per executor
    unsupported_causes.csv    Table 21: grouped causes of unsupported predicates
    stored_vs_fresh.csv       Table 22: stored verdicts against this re-execution
    stored_vs_fresh_summary.csv  counts behind Table 22 and the verdict agreement rate
"""

from __future__ import annotations

from pathlib import Path

import common
import pandas as pd


def execute_candidates(runs: pd.DataFrame, cand: pd.DataFrame, work_dir: Path) -> pd.DataFrame:
    """One engine verdict per candidate of every analysis run."""
    labels = common.short_labels(runs)
    frames = []
    for run_id in common.analysis_runs(runs):
        group = cand[cand["run_id"] == run_id]
        with common.RuleRunner(run_id, work_dir) as runner:
            frames.append(runner.execute(common.rules_from_frame(group)))  # pyright: ignore[reportArgumentType]
        print(f"executed {len(group):5d} candidates for {labels[run_id]}")
    execd = pd.concat(frames, ignore_index=True)
    execd["outcome"] = execd.apply(common.classify_outcome, axis=1)
    return execd.drop(columns=["sample_violations", "rendered_sql"], errors="ignore")


def preview_coverage(execd: pd.DataFrame) -> pd.DataFrame:
    """Table 4: previewable share of all, sealed and unsealed candidates."""

    def summary(frame: pd.DataFrame, label: str) -> dict:
        return {
            "Set": label,
            "Rules": len(frame),
            "Previewable": int((frame["status"] != "NOT_EXECUTABLE").sum()),
            "Previewable share": (frame["status"] != "NOT_EXECUTABLE").mean(),
            "Fires on clean": (frame["n_violations"] > 0).mean(),
            "Flags nothing": ((frame["status"] == "PASS") & (frame["n_violations"] == 0)).mean(),
            "Error": (frame["status"] == "ERROR").mean(),
        }

    return pd.DataFrame(
        [
            summary(execd, "All candidates"),
            summary(execd[execd["sealed"]], "Sealed candidates"),  # pyright: ignore[reportArgumentType]
            summary(execd[~execd["sealed"]], "Not sealed"),  # pyright: ignore[reportArgumentType]
        ]
    )


def executor_outcomes(execd: pd.DataFrame) -> pd.DataFrame:
    """Table 20: verdict counts per executor."""
    table = pd.crosstab(execd["executor"], execd["status"], margins=True, margins_name="Total")
    table = table.reindex(columns=["PASS", "FAIL", "NOT_EXECUTABLE", "ERROR", "Total"], fill_value=0)
    return table.reset_index().rename(columns={"NOT_EXECUTABLE": "Unsupported"})


def unsupported_cause(message: str) -> str:
    """Group the engine's message for an unsupported predicate into one cause."""
    text = message or ""
    if text.startswith("Predicate references unknown table/alias"):
        return "Unknown table or alias"
    if text.startswith("Documentation-only rule"):
        return "Empty or documentation-only predicate"
    if text.startswith(("Could not parse cardinality bound", "Could not parse referential predicate")):
        return "Recognized family but parameters could not be parsed"
    if text.startswith("Unsupported aggregate predicate"):
        return "Aggregate form with no executor"
    return "SQL parsing, binding, safety, or missing-column checks"


def unsupported_causes(execd: pd.DataFrame) -> pd.DataFrame:
    """Table 21: unsupported predicates grouped by cause."""
    unsupported = execd[execd["status"] == "NOT_EXECUTABLE"]
    causes = unsupported["message"].fillna("").map(unsupported_cause)  # pyright: ignore[reportAttributeAccessIssue]
    table = causes.value_counts().rename_axis("Unsupported condition").reset_index(name="Candidates")
    total = pd.DataFrame([{"Unsupported condition": "Total", "Candidates": int(table["Candidates"].sum())}])  # pyright: ignore[reportArgumentType]
    return pd.concat([table, total], ignore_index=True)


def stored_vs_fresh(runs: pd.DataFrame, execd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join the verdicts stored at review time to this re-execution."""
    stored = pd.concat([common.load_violations(r) for r in common.analysis_runs(runs)], ignore_index=True)
    joined = stored.merge(
        execd[["run_id", "rule_id", "status", "n_violations"]],
        on=["run_id", "rule_id"],
        how="inner",
        suffixes=("_stored", "_rerun"),
    )
    changed = joined["status_stored"] != joined["status_rerun"]
    newly_executable = changed & (joined["status_stored"] == "NOT_EXECUTABLE")
    no_longer = changed & (joined["status_rerun"] == "NOT_EXECUTABLE")
    verdict_changed = changed & ~newly_executable & ~no_longer
    both_ran = joined[(joined["status_stored"] != "NOT_EXECUTABLE") & (joined["status_rerun"] != "NOT_EXECUTABLE")]
    classes = pd.DataFrame(
        [
            ("Newly executable under the current engine", int(newly_executable.sum())),
            ("No longer executable", int(no_longer.sum())),
            ("Pass/fail verdict changed", int(verdict_changed.sum())),
            ("Unchanged or unsupported in both reports", int((~changed).sum())),
            ("Joined total", len(joined)),
        ],
        columns=["Comparison class", "Rules"],
    )
    summary = pd.DataFrame(
        [
            ("Stored verdicts", len(stored)),
            ("Stored verdicts joined to a candidate", len(joined)),
            ("Executed in both reports", len(both_ran)),
            ("Same status in both reports", int((both_ran["status_stored"] == both_ran["status_rerun"]).sum())),
            ("Same status share", float((both_ran["status_stored"] == both_ran["status_rerun"]).mean())),
            (
                "Same violation count share",
                float((both_ran["n_violations_stored"] == both_ran["n_violations_rerun"]).mean()),
            ),
        ],
        columns=["Statistic", "Value"],
    )
    return classes, summary


def main() -> None:
    """Parse arguments and write the output files."""
    parser = common.base_parser(__doc__.splitlines()[0])  # pyright: ignore[reportOptionalMemberAccess]
    parser.add_argument("--work", type=Path, help="Scratch folder for table copies (default: <out>/_work)")
    args = parser.parse_args()
    common.configure(args.runs, run_ids_file=args.run_ids)
    runs = common.discover_runs()
    cand = common.load_all_candidates(runs)
    execd = execute_candidates(runs, cand, args.work or args.out / "_work")
    common.write_csv(execd, args.out, "candidate_execution")
    execd = execd.merge(cand[["run_id", "rule_id", "sealed"]], on=["run_id", "rule_id"], how="left")
    common.write_csv(preview_coverage(execd), args.out, "preview_coverage")
    common.write_csv(executor_outcomes(execd), args.out, "executor_outcomes")
    common.write_csv(unsupported_causes(execd), args.out, "unsupported_causes")
    classes, summary = stored_vs_fresh(runs, execd)
    common.write_csv(classes, args.out, "stored_vs_fresh")
    common.write_csv(summary, args.out, "stored_vs_fresh_summary")


if __name__ == "__main__":
    main()
