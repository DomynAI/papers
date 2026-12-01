# Analysis scripts

These scripts compute the tables and statistics in the paper's evaluation from
completed VERITY runs. They read the artefacts the pipeline writes into each run
directory. They make no LLM calls and rerun no pipeline stage. The only
computation beyond counting is offline predicate execution with the rule engine
in `verity_builder/execution`.

To use them, run the pipeline on your data through the app, seal a pack, and
point the scripts at the runs folder.

## What each script produces

| Paper | Script | Output file |
|---|---|---|
| Table 2, corpus totals | `corpus.py` | `corpus.csv` |
| Duplicate and subsumed candidates collapsed (Appendix D.3) | `corpus.py` | `rule_flow.csv` |
| Extra verdicts linked to an earlier seal (Table 5) | `corpus.py` | `stale_verdicts.csv` |
| Table 3, lane distribution and seal rates | `review.py` | `lane_yield.csv` |
| Table 16, rule-family groups | `review.py` | `family_group.csv` |
| Table 17, stability calibration | `review.py` | `stability_bins.csv` |
| ECE, mean stability of sealed and dropped candidates | `review.py` | `stability_summary.csv` |
| Table 19, seal rate by most disputed audit step | `review.py` | `disagreement_axis.csv` |
| Table 4, local preview coverage | `preview.py` | `preview_coverage.csv` |
| Table 20, outcomes per executor | `preview.py` | `executor_outcomes.csv` |
| Table 21, causes of unsupported predicates | `preview.py` | `unsupported_causes.csv` |
| Table 22 and reproduced verdicts (Table 5) | `preview.py` | `stored_vs_fresh.csv`, `stored_vs_fresh_summary.csv` |
| Table 5, registry integrity and dry-run partition | `integrity.py` | `integrity_summary.csv`, `invalidation.csv` |
| Table 5, avoided generation time | `integrity.py` | `resume.csv` |
| Table 6, three-stream comparison | `streams.py` | `stream_comparison.csv` |
| Table 7, displayed predicate against template SQL | `streams.py` | `review_list_forms.csv` |
| Table 23, stream sizes per dataset | `streams.py` | `stream_sizes.csv` |
| Table 24, predicate availability and executability | `streams.py` | `stream_predicates.csv` |
| Table 25, ordering signals | `streams.py` | `ordering_signals.csv` |

## Running them

Run from the repository root, with the package installed. `RUNS` is the folder
that holds one directory per run. `OUT` receives the CSV files.

```sh
python analysis/corpus.py    --runs RUNS --out OUT
python analysis/review.py    --runs RUNS --out OUT
python analysis/preview.py   --runs RUNS --out OUT
python analysis/integrity.py --runs RUNS --out OUT --registry verity_builder.db
python analysis/streams.py   --runs RUNS --out OUT --llm-only LLM_ONLY_DIR
```

Run `preview.py` before `streams.py`. It writes `candidate_execution.csv`,
which `streams.py` reads from the same `OUT` folder.

Options shared by all scripts:

- `--run-ids FILE` restricts the analysis to the run ids listed in the file,
  one per line. Without it, every run with a candidate list and a sealed pack is
  used, except runs that lost more than half of their signals before the L2 audit.

Script-specific options:

- `integrity.py --registry` is the SQLite database the pipeline writes
  (`VERITY_DB_URL`, by default `verity_builder.db` in the folder the app started
  from). The registry stores absolute paths. If the runs folder has moved since
  the runs were made, pass its old location with `--old-runs-path`.
- `streams.py --llm-only` is the folder with the LLM-only baseline's outputs,
  one subfolder per dataset. The baseline exists only for some datasets, and
  every three-way statistic uses those "paired" runs. Appendix D.1 of the paper
  gives the baseline's prompt.
- `preview.py` and `streams.py` take `--work DIR` for temporary table copies.
  The default is `OUT/_work`, removed when the scripts finish.

## Things to know

- The rule engine stops evaluating a predicate after 5 seconds and reports it
  as not executable. On very large tables a slower machine can turn a few
  verdicts from executable to not executable.
- The scripts never write into a run directory or the registry.
- Paper numbers depend on the runs being complete. A run that is missing its
  candidate list or sealed pack is skipped with a warning. A run missing other
  artefacts (for example its context bundles or its execution report) still
  enters the analysis, and the affected counts come out lower.
