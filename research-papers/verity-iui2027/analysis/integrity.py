# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Artefact integrity and resumption bookkeeping.

Reads the artefact registry (the SQLite database the pipeline writes, set with
VERITY_DB_URL) and rehashes every registered file. Nothing is written to the
registry or to the runs.

Outputs:
    integrity.csv          per run: registered artefacts that match, mismatch or are missing
    integrity_summary.csv  registered, present, matching and missing counts, and the
                           cause of each missing entry
    invalidation.csv       per run and changed stage: artefacts reused and invalidated
    resume.csv             generation time a valid stage seal lets a rerun skip
    stage_timings.csv      logged L2 sub-stage durations per run
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import common
import numpy as np
import pandas as pd

STAGE_ORDER = ["stage1", "stage2", "stage3", "stage4", "stage_l2", "stage_execute"]

# Sub-stages already finished at each resume checkpoint.
CHECKPOINTS = [
    ("Cold start", []),
    ("After signal collection", ["signal_collection", "domain_inference"]),
    ("After sampling + packing", ["signal_collection", "domain_inference", "sample_selection", "context_packing"]),
    (
        "After drafting (L2 sealed)",
        [
            "signal_collection",
            "domain_inference",
            "sample_selection",
            "context_packing",
            "self_consistency",
            "dpp",
            "typing",
            "stream_regeneration",
        ],
    ),
]


def verify(path: str, sha256: str) -> str:
    """Whether a registered file is missing, matches its recorded SHA-256, or differs."""
    file = Path(path)
    if not file.exists():
        return "missing"
    digest = hashlib.sha256()
    with file.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return "match" if digest.hexdigest() == sha256 else "mismatch"


def why_missing(row: pd.Series) -> str:
    """Separate housekeeping from provenance defects among unresolvable entries."""
    if not str(Path(row["path"])).startswith(str(common.RUNS_DIR)):  # pyright: ignore[reportArgumentType]
        return "registered outside the runs folder"
    if not (common.RUNS_DIR / row["run_id"]).exists():
        return "run directory deleted"
    return "artefact deleted from existing run"


def integrity(registry: pd.DataFrame, labels: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run hash verdicts and the summary counts for Table 5."""
    registry = registry.copy()
    registry["verdict"] = [verify(p, h) for p, h in zip(registry["path"], registry["sha256"], strict=True)]
    per_run = (
        registry.groupby("run_id")["verdict"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["match", "mismatch", "missing"], fill_value=0)  # pyright: ignore[reportCallIssue]
    )
    per_run["Artefacts"] = per_run.sum(axis=1)
    per_run["Dataset"] = [labels.get(r, "(directory deleted)") for r in per_run.index]
    per_run = per_run.reset_index()[["run_id", "Dataset", "Artefacts", "match", "mismatch", "missing"]]

    present = registry[registry["verdict"] != "missing"]
    absent = registry[registry["verdict"] == "missing"].copy()
    absent["cause"] = absent.apply(why_missing, axis=1)
    rows = [
        ("Registered entries", len(registry)),
        ("Entries that resolve to a file", len(present)),
        ("Files matching recorded hash", int((present["verdict"] == "match").sum())),
        ("Files with a different hash", int((present["verdict"] == "mismatch").sum())),
        ("Unavailable entries", len(absent)),
    ]
    rows += [(f"Unavailable: {cause}", n) for cause, n in absent["cause"].value_counts().items()]  # pyright: ignore[reportAttributeAccessIssue]
    return per_run, pd.DataFrame(rows, columns=["Statistic", "Value"])  # pyright: ignore[reportReturnType]


def invalidation(registry: pd.DataFrame, run_ids: list[str], labels: dict) -> tuple[pd.DataFrame, bool]:
    """Dry run: if stage k changed, the stages before it are reused and the rest recomputed.

    The partition is exact when reused plus invalidated always equals the run's
    registered artefacts, and monotonic when reuse never shrinks at later stages.
    """
    rows = []
    for run_id in run_ids:
        reg = registry[registry["run_id"] == run_id]
        stages = [s for s in STAGE_ORDER if s in set(reg["stage_id"])]
        for i, changed in enumerate(stages):
            rows.append(
                {
                    "run_id": run_id,
                    "Dataset": labels[run_id],
                    "Changed stage": changed,
                    "Artefacts reused": int(reg["stage_id"].isin(stages[:i]).sum()),  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
                    "Artefacts invalidated": int(reg["stage_id"].isin(stages[i:]).sum()),  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
                }
            )
    table = pd.DataFrame(rows)
    exact = True
    for run_id, group in table.groupby("run_id"):
        total = len(registry[registry["run_id"] == run_id])
        if not ((group["Artefacts reused"] + group["Artefacts invalidated"]) == total).all():  # pyright: ignore[reportAttributeAccessIssue]
            exact = False
        if not group["Artefacts reused"].is_monotonic_increasing:
            exact = False
    return table, exact


def stage_timings(run_ids: list[str], labels: dict) -> pd.DataFrame:
    """Logged L2 sub-stage durations, in seconds, per run."""
    rows = []
    for run_id in run_ids:
        timings = common.load_meta(run_id).get("timings_s", {})
        rows.append({"Dataset": labels[run_id], **{k: float(v) for k, v in timings.items()}})
    return pd.DataFrame(rows).set_index("Dataset").fillna(0.0)


def resume(timings: pd.DataFrame) -> pd.DataFrame:
    """Generation time a rerun skips when it resumes at each checkpoint."""
    rows = []
    for name, done in CHECKPOINTS:
        avoided = timings[[c for c in done if c in timings.columns]].sum(axis=1)
        rows.append(
            {
                "Resume checkpoint": name,
                "Compute avoided (min)": avoided.sum() / 60,
                "Share of generation cost": avoided.sum() / timings.sum().sum(),
                "Median per run (min)": (avoided / 60).median(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Parse arguments and write the output files."""
    parser = common.base_parser(__doc__.splitlines()[0])  # pyright: ignore[reportOptionalMemberAccess]
    parser.add_argument("--registry", type=Path, required=True, help="The pipeline's SQLite artefact registry")
    parser.add_argument(
        "--old-runs-path",
        help="The registry stores absolute paths. If the runs folder has moved, give its old "
        "location here and those paths are read from --runs instead.",
    )
    args = parser.parse_args()
    common.configure(args.runs, run_ids_file=args.run_ids)
    runs = common.discover_runs()
    run_ids = common.analysis_runs(runs)
    labels = common.short_labels(runs)

    registry = common.load_artifact_registry(args.registry)
    if args.old_runs_path:
        old = str(Path(args.old_runs_path)).rstrip("/") + "/"
        registry["path"] = [str(common.RUNS_DIR / p[len(old) :]) if p.startswith(old) else p for p in registry["path"]]
    per_run, summary = integrity(registry, labels)
    table, exact = invalidation(registry, run_ids, labels)
    summary = pd.concat(
        [summary, pd.DataFrame([("Dry-run partition exact and monotonic", exact)], columns=["Statistic", "Value"])],
        ignore_index=True,
    )
    timings = stage_timings(run_ids, labels)
    share = timings.sum() / timings.sum().sum()
    summary = pd.concat(
        [
            summary,
            pd.DataFrame(
                [
                    ("Logged L2 generation time (h)", timings.sum().sum() / 3600),
                    ("Share of that time spent on repeated drafting", float(share.get("self_consistency", np.nan))),
                ],
                columns=["Statistic", "Value"],
            ),
        ],
        ignore_index=True,
    )
    common.write_csv(per_run, args.out, "integrity")
    common.write_csv(summary, args.out, "integrity_summary")
    common.write_csv(table, args.out, "invalidation")
    common.write_csv(resume(timings), args.out, "resume")
    common.write_csv(timings.reset_index(), args.out, "stage_timings")


if __name__ == "__main__":
    main()
