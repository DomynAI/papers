# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Three candidate streams over the same tables: review list, symbolic only, LLM only.

The review list is VERITY's L2 output. The symbolic-only stream is the L0 and L1
signals before the LLM audit. The LLM-only stream is a separate baseline that
sees documentation and sample rows but no profiling or dependency mining. It
exists only for some runs ("paired" runs), so three-way statistics use those runs.

Run preview.py first: this script reuses its candidate_execution.csv for the
review list and executes the other two streams itself.

Outputs:
    stream_sizes.csv          Table 23: candidates per stream and dataset, with pooled rows
    stream_comparison.csv     Table 6: per stream over the paired runs
    stream_predicates.csv     Table 24: predicate field present and executable, per stream
    review_list_forms.csv     Table 7: the displayed predicate against the stored template SQL
    ordering_signals.csv      Table 25: coverage and spread of each stream's ordering signal
    stream_execution.csv      engine verdicts for the symbolic and LLM-only predicates
"""

from __future__ import annotations

import re
from pathlib import Path

import common
import duckdb
import numpy as np
import pandas as pd

STREAMS = {
    "Review list": common.load_candidates,
    "Symbolic only": common.load_symbolic_signals,
    "LLM only": common.load_llm_only_rules,
}
FIELDS = [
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
]


def collect_items(run_ids: list[str], paired: list[str], labels: dict) -> pd.DataFrame:
    """All candidates of the three streams, one row per candidate."""
    frames = []
    for run_id in run_ids:
        for stream, load in STREAMS.items():
            if stream == "LLM only" and run_id not in paired:
                continue
            frame = load(run_id)[FIELDS].copy()
            frame["stream"] = stream
            frames.append(frame)
    items = pd.concat(frames, ignore_index=True)
    items["dataset"] = items["run_id"].map(labels)  # pyright: ignore[reportArgumentType]
    items["has_predicate"] = items["formal_predicate"].fillna("").str.strip().ne("")
    items["multi_col"] = items["n_columns"] > 1
    items["is_relational"] = items["family_group"] == "Relational"
    items["paired"] = items["run_id"].isin(paired)
    return items


def stream_sizes(items: pd.DataFrame, runs: pd.DataFrame, run_ids: list[str], paired: list[str]) -> pd.DataFrame:
    """Table 23: candidates per stream and dataset, with pooled rows."""
    labels = common.short_labels(runs)
    cols = dict(zip(runs["run_id"], runs["n_cols"], strict=True))
    rows_ = dict(zip(runs["run_id"], runs["n_rows"], strict=True))
    tables = dict(zip(runs["run_id"], runs["n_tables"], strict=True))
    counts = items.pivot_table(index="run_id", columns="stream", values="rule_id", aggfunc="size")
    out = []
    for run_id in run_ids:
        row = {
            "Dataset": labels[run_id],
            "Paired": run_id in paired,
            "Tables": tables[run_id],
            "Rows": rows_[run_id],
            "Cols": cols[run_id],
        }
        for stream in STREAMS:
            n = counts.loc[run_id].get(stream, np.nan)
            row[stream] = n
            row[f"{stream} per column"] = n / cols[run_id]
        out.append(row)

    def pooled(name: str, ids: list[str], streams: list[str]) -> dict:
        n_cols = sum(cols[r] for r in ids)
        row = {
            "Dataset": name,
            "Paired": None,
            "Tables": sum(tables[r] for r in ids),
            "Rows": sum(rows_[r] for r in ids),
            "Cols": n_cols,
        }
        for stream in STREAMS:
            n = counts.loc[ids, stream].sum() if stream in streams else np.nan
            row[stream] = n
            row[f"{stream} per column"] = n / n_cols
        return row

    out.append(pooled(f"Pooled ({len(run_ids)} runs)", run_ids, ["Review list", "Symbolic only"]))
    out.append(pooled(f"Pooled ({len(paired)} paired)", paired, list(STREAMS)))
    return pd.DataFrame(out)


def execute_streams(items: pd.DataFrame, run_ids: list[str], paired: list[str], work_dir: Path) -> pd.DataFrame:
    """Run the symbolic-only and LLM-only predicates through the shipped engine."""
    verdicts = []
    for run_id in run_ids:
        for stream in ("Symbolic only", "LLM only"):
            if stream == "LLM only" and run_id not in paired:
                continue
            frame = items[
                (items["run_id"] == run_id)
                & (items["stream"] == stream)
                & items["has_predicate"]
                & items["table"].notna()
            ]
            with common.RuleRunner(run_id, work_dir) as runner:
                out = runner.execute(common.rules_from_frame(frame))  # pyright: ignore[reportArgumentType]
            out["stream"] = stream
            verdicts.append(out)
            print(f"executed {len(frame):5d} {stream} predicates for {run_id}")
    new = pd.concat(verdicts, ignore_index=True)
    new["outcome"] = new.apply(common.classify_outcome, axis=1)
    return new[["run_id", "rule_id", "stream", "status", "executor", "outcome"]]  # pyright: ignore[reportReturnType]


def attach_execution(items: pd.DataFrame, review_exec: pd.DataFrame, stream_exec: pd.DataFrame) -> pd.DataFrame:
    """Mark each candidate as executable or not, from the engine verdicts."""
    review = review_exec[["run_id", "rule_id", "outcome"]].assign(stream="Review list")
    execution = pd.concat([review, stream_exec[["run_id", "rule_id", "stream", "outcome"]]], ignore_index=True)
    execution["executes"] = ~execution["outcome"].isin(["not executable", "execution error"])  # pyright: ignore[reportAttributeAccessIssue]
    items = items.merge(
        execution[["run_id", "rule_id", "stream", "executes"]],  # pyright: ignore[reportArgumentType]
        on=["run_id", "rule_id", "stream"],
        how="left",
    )
    items["executes"] = items["executes"].fillna(value=False).astype(bool)
    return items


def template_sql_binds(run_ids: list[str]) -> pd.DataFrame:
    """Whether each L2 rule's stored template SQL binds against the run's schema.

    The check runs EXPLAIN against empty copies of the run's tables, which gives
    DuckDB the schema without reading any rows.
    """
    rows = []
    for run_id in run_ids:
        catalog = common.read_json(common.run_dir(run_id) / common.F_L2) or {}
        conjectured = common.read_json(common.run_dir(run_id) / common.F_L2_CONJ) or {}
        rules = [r for tier in (catalog.get("tiers") or {}).values() for r in tier] + conjectured.get("rules", [])
        conn = duckdb.connect(":memory:")
        tables = {}
        for table in common.load_ingest(run_id).get("tables") or []:
            table_id = table["table_id"]
            path = common.run_dir(run_id) / "00_tables" / f"{table_id}.parquet"
            if not path.exists():
                continue
            name = "t_" + table_id.replace("-", "_")
            conn.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{path.as_posix()}') LIMIT 0")
            tables[table_id] = name
        for rule in rules:
            sql = (rule.get("executable_sql") or "").strip()
            table_id = rule.get("table")
            name = tables.get(table_id)
            binds = False
            if sql and name:
                # The stored SQL names its table by id; point it at the empty copy.
                patched = re.sub(rf'(?<![\w"]){re.escape(table_id)}(?![\w"])', name, sql)
                try:
                    conn.execute(f"EXPLAIN {patched}")
                    binds = True
                except Exception:  # noqa: BLE001  any failure means the SQL does not bind
                    binds = False
            rows.append(
                {
                    "run_id": run_id,
                    "rule_id": rule.get("rule_id"),
                    "has_template_sql": bool(sql),
                    "template_sql_binds": binds,
                }
            )
        conn.close()
    return pd.DataFrame(rows)


def review_list_forms(items: pd.DataFrame, template: pd.DataFrame, paired: list[str]) -> pd.DataFrame:
    """Table 7: displayed predicate against stored template SQL."""
    rows = []
    for scope, ids in (("paired runs", paired), ("all runs", sorted(items["run_id"].unique()))):
        review = items[(items["stream"] == "Review list") & items["run_id"].isin(ids)]
        joined = review[["run_id", "rule_id", "executes"]].merge(template, on=["run_id", "rule_id"], how="inner")  # pyright: ignore[reportAttributeAccessIssue]
        n = len(joined)
        not_exec = ~joined["executes"]
        rows += [
            (scope, "Candidates", n, 1.0),
            (scope, "Displayed predicate executes", int(joined["executes"].sum()), joined["executes"].mean()),  # pyright: ignore[reportArgumentType]
            (scope, "Current engine does not support it", int(not_exec.sum()), not_exec.mean()),  # pyright: ignore[reportArgumentType]
            (
                scope,
                "Unsupported, but template SQL binds",
                int((not_exec & joined["template_sql_binds"]).sum()),
                (not_exec & joined["template_sql_binds"]).mean(),
            ),
            (scope, "Template SQL binds", int(joined["template_sql_binds"].sum()), joined["template_sql_binds"].mean()),  # pyright: ignore[reportArgumentType]
            (
                scope,
                "Executes, but template SQL does not bind",
                int((joined["executes"] & ~joined["template_sql_binds"]).sum()),
                (joined["executes"] & ~joined["template_sql_binds"]).mean(),
            ),
        ]
    return pd.DataFrame(rows, columns=["Scope", "Measure", "Candidates", "Share"])


def spread(series: pd.Series) -> dict:
    """Coverage and spread of one ordering signal."""
    values = pd.to_numeric(series, errors="coerce").dropna()  # pyright: ignore[reportAttributeAccessIssue]
    q1, q3 = values.quantile([0.25, 0.75])  # pyright: ignore[reportAttributeAccessIssue]
    return {
        "n": len(values),
        "Distinct": values.nunique(),  # pyright: ignore[reportAttributeAccessIssue]
        "IQR": q3 - q1,
        "Mode share": values.value_counts(normalize=True).iloc[0],  # pyright: ignore[reportCallIssue]
        "Min": values.min(),  # pyright: ignore[reportAttributeAccessIssue]
        "Max": values.max(),  # pyright: ignore[reportAttributeAccessIssue]
    }


def main() -> None:
    """Parse arguments and write the output files."""
    parser = common.base_parser(__doc__.splitlines()[0])  # pyright: ignore[reportOptionalMemberAccess]
    parser.add_argument("--llm-only", type=Path, required=True, help="Folder with the LLM-only baseline's outputs")
    parser.add_argument("--work", type=Path, help="Scratch folder for table copies (default: <out>/_work)")
    args = parser.parse_args()
    common.configure(args.runs, args.llm_only, args.run_ids)
    review_exec_path = args.out / "candidate_execution.csv"
    if not review_exec_path.exists():
        message = f"{review_exec_path} not found. Run preview.py with the same --out first."
        raise SystemExit(message)

    runs = common.discover_runs()
    run_ids = common.analysis_runs(runs)
    labels = common.short_labels(runs)
    paired = [r for r in run_ids if common.has_llm_only_counterpart(r)]
    print(f"{len(run_ids)} runs, {len(paired)} with the LLM-only baseline")

    items = collect_items(run_ids, paired, labels)
    common.write_csv(stream_sizes(items, runs, run_ids, paired), args.out, "stream_sizes")

    stream_exec = execute_streams(items, run_ids, paired, args.work or args.out / "_work")
    common.write_csv(stream_exec, args.out, "stream_execution")
    items = attach_execution(items, pd.read_csv(review_exec_path), stream_exec)
    three = items[items["paired"]]

    n_cols_paired = int(runs.set_index("run_id").loc[paired, "n_cols"].sum())
    comparison, predicates = [], []
    for stream in STREAMS:
        d = three[three["stream"] == stream]
        comparison.append(
            {
                "Stream": stream,
                "Candidates presented": len(d),
                "Candidates per column": len(d) / n_cols_paired,
                "Multi-column share": d["multi_col"].mean(),
                "Relational-family share": d["is_relational"].mean(),
                "Carries a predicate": d["has_predicate"].mean(),
                "Locally previewable predicate": d["executes"].mean(),
            }
        )
        predicates.append(
            {
                "Stream": stream,
                "Candidates": len(d),
                "Predicate field": d["has_predicate"].mean(),
                "Executable": d["executes"].mean(),
            }
        )
    common.write_csv(pd.DataFrame(comparison), args.out, "stream_comparison")
    common.write_csv(pd.DataFrame(predicates), args.out, "stream_predicates")

    template = template_sql_binds(run_ids)
    common.write_csv(review_list_forms(items, template, paired), args.out, "review_list_forms")

    review_paired = pd.concat([common.load_candidates(r) for r in paired], ignore_index=True)
    symbolic_paired = pd.concat([common.load_symbolic_signals(r) for r in paired], ignore_index=True)
    llm_only = pd.concat([common.load_llm_only_rules(r) for r in paired], ignore_index=True)
    signals = pd.DataFrame(
        [
            {"Stream signal": "Review-list stability", **spread(review_paired["stability_score"])},  # pyright: ignore[reportArgumentType]
            {"Stream signal": "Symbolic support", **spread(symbolic_paired["support_rate"])},  # pyright: ignore[reportArgumentType]
            {"Stream signal": "LLM-only confidence", **spread(llm_only["confidence"])},  # pyright: ignore[reportArgumentType]
        ]
    )
    signals["Records"] = [len(review_paired), len(symbolic_paired), len(llm_only)]
    signals["LLM-only status values"] = ["", "", ", ".join(sorted(llm_only["status"].dropna().astype(str).unique()))]
    common.write_csv(signals, args.out, "ordering_signals")


if __name__ == "__main__":
    main()
