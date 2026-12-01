# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Review lanes, rule families, stability calibration and audit disagreement.

Outputs:
    lane_yield.csv             Table 3: candidates, share, seal rate and share of sealed per lane
    family_group.csv           Table 16: candidates, share and seal rate per rule-family group
    stability_bins.csv         Table 17: stability calibration in ten bins
    stability_summary.csv      ECE, and mean stability of sealed and dropped candidates
                               in all lanes and within Needs judgment
    disagreement_axis.csv      Table 19: seal rate by the audit step with the lowest agreement
"""

from __future__ import annotations

import common
import pandas as pd


def lane_yield(cand: pd.DataFrame) -> pd.DataFrame:
    """Table 3: candidates and seal rate per lane."""
    table = (
        cand.groupby("lane_label").agg(Candidates=("sealed", "size"), Sealed=("sealed", "sum")).reindex(common.LANES)
    )
    table["Seal rate in lane"] = table["Sealed"] / table["Candidates"]  # pyright: ignore[reportIndexIssue]
    table["Share of candidates"] = table["Candidates"] / table["Candidates"].sum()  # pyright: ignore[reportIndexIssue]
    table["Share of sealed pack"] = table["Sealed"] / table["Sealed"].sum()  # pyright: ignore[reportIndexIssue]
    return table.reset_index().rename(columns={"lane_label": "Lane"})


def family_groups(cand: pd.DataFrame) -> pd.DataFrame:
    """Table 16: candidates, Needs-judgment share and seal rate per family group."""
    table = cand.groupby("family_group").agg(
        Candidates=("rule_id", "size"),
        **{"%Needs judgment": ("lane_label", lambda s: (s == "Needs judgment").mean())},
        Sealed=("sealed", "sum"),
    )
    table["Share"] = table["Candidates"] / table["Candidates"].sum()  # pyright: ignore[reportIndexIssue]
    table["Seal rate"] = table["Sealed"] / table["Candidates"]  # pyright: ignore[reportIndexIssue]
    return (
        table.sort_values("Candidates", ascending=False).reset_index().rename(columns={"family_group": "Family group"})  # pyright: ignore[reportCallIssue]
    )


def stability_summary(cand: pd.DataFrame) -> pd.DataFrame:
    """ECE and mean stability of sealed and dropped candidates."""
    needs = cand[cand["lane_label"] == "Needs judgment"]
    rows = [
        ("ECE over all candidates", common.expected_calibration_error(cand["stability_score"], cand["sealed"])),  # pyright: ignore[reportArgumentType]
        ("Mean stability, sealed", cand.loc[cand["sealed"], "stability_score"].mean()),
        ("Mean stability, dropped", cand.loc[~cand["sealed"], "stability_score"].mean()),
        ("Mean stability, sealed, Needs judgment", needs.loc[needs["sealed"], "stability_score"].mean()),
        ("Mean stability, dropped, Needs judgment", needs.loc[~needs["sealed"], "stability_score"].mean()),
        ("Candidates with stability 0", int((cand["stability_score"] == 0).sum())),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def disagreement_axis(cand: pd.DataFrame) -> pd.DataFrame:
    """Seal rate grouped by the audit step where the repeated drafts agreed least."""
    axis = cand[cand["disagreement_step"].notna()].copy()
    axis["Step"] = axis["disagreement_step"].astype(int).map(lambda i: f"{i}. {common.AUDIT_STEPS.get(i, '?')}")  # pyright: ignore[reportAttributeAccessIssue]
    pooled = axis.groupby("Step").agg(Candidates=("rule_id", "size"), Sealed=("sealed", "sum"))
    pooled["Pooled seal rate"] = pooled["Sealed"] / pooled["Candidates"]  # pyright: ignore[reportIndexIssue]
    needs = axis[axis["lane_label"] == "Needs judgment"]
    within = needs.groupby("Step")["sealed"].agg(["size", "mean"])  # pyright: ignore[reportAttributeAccessIssue]
    pooled["Candidates in Needs judgment"] = within["size"]  # pyright: ignore[reportIndexIssue]
    pooled["Seal rate within Needs judgment"] = within["mean"]  # pyright: ignore[reportIndexIssue]
    return pooled.sort_values("Candidates", ascending=False).reset_index()  # pyright: ignore[reportCallIssue]


def main() -> None:
    """Parse arguments and write the output files."""
    args = common.base_parser(__doc__.splitlines()[0]).parse_args()  # pyright: ignore[reportOptionalMemberAccess]
    common.configure(args.runs, run_ids_file=args.run_ids)
    runs = common.discover_runs()
    cand = common.load_all_candidates(runs)
    print(f"{len(cand):,} candidates from {cand['run_id'].nunique()} runs")
    common.write_csv(lane_yield(cand), args.out, "lane_yield")
    common.write_csv(family_groups(cand), args.out, "family_group")
    common.write_csv(common.reliability_bins(cand["stability_score"], cand["sealed"]), args.out, "stability_bins")  # pyright: ignore[reportArgumentType]
    common.write_csv(stability_summary(cand), args.out, "stability_summary")
    common.write_csv(disagreement_axis(cand), args.out, "disagreement_axis")


if __name__ == "__main__":
    main()
