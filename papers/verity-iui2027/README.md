# VERITY: Human-VERified Rules for Tabular Data IntegrITY

Code for the paper *VERITY: Human-VERified Rules for Tabular Data IntegrITY*, by Krati Saxena,
Bhaskarjit Sarmah and Stefano Pasquali, at IUI '27, the 32nd International Conference on
Intelligent User Interfaces (Helsinki, February 2027).

VERITY turns a table into candidate data-quality rules and lets a person review, revise and
approve them. A rule is a machine-checkable requirement on the data, such as "`age` is never
negative". Statistical profiling and dependency mining propose rules. An LLM audits each proposal
several times and drafts its formal predicate. The review workspace, which is the subject of the
paper, shows each candidate with its evidence and the points where the LLM drafts disagree. Approved
rules are sealed into a versioned rule pack that can be run against the data or exported.

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13.

```bash
uv sync --locked
uv run python run_verity_web.py     # http://127.0.0.1:5001
```

Upload a CSV, Excel or Parquet file on the start page, then run the stages on the pipeline screen.

Stage 5 (contextual rule mining) and drafting a rule from natural language need an
OpenAI-compatible LLM endpoint. Every other stage runs without a key: profiling, mining, triage,
inspection, previews, sealing, execution and export. To use an endpoint, copy `.env.example` to
`.env` and set at least:

```env
VERITY_LLM_BASE_URL=http://localhost:8000/v1
VERITY_LLM_API_KEY=your_api_key_here
VERITY_L2_ORACLE_MODEL=Qwen/Qwen3.5-397B-A17B
```

- [HOWTO.md](HOWTO.md): the end-to-end walkthrough and every screen in the workspace.
- [LLM_CONFIG.md](LLM_CONFIG.md): endpoint and model settings.
- [verity_web/README.md](verity_web/README.md): the review interface, its routes and known limits.

---

## Configuration

Settings come from environment variables or a `.env` file in the project root.
[.env.example](.env.example) lists every variable with one line on what it does.

- **Model provider:** any OpenAI-compatible chat-completions endpoint, such as OpenAI, a hosted
  provider, or a local vLLM or Ollama server. Set `VERITY_LLM_BASE_URL`, `VERITY_LLM_API_KEY` and
  `VERITY_L2_ORACLE_MODEL`. [LLM_CONFIG.md](LLM_CONFIG.md) shows how to serve the default model
  with vLLM.
- **Stage 5 parameters**, such as the number of audit drafts, are set per run on the pipeline
  screen.
- **Folders:** `VERITY_RUNS_ROOT`, `VERITY_UPLOAD_DIR`, `VERITY_EXPORT_DIR` and `VERITY_DB_URL`.

---

## Pipeline

Each stage consumes the artefact produced by the previous one and writes its own under
`runs/<run_id>/`. A run is identified by `sha256(file, seed, pipeline_version)`, so the same input at
the same seed always resolves to the same run directory.

| # | Stage | Output |
|---|---|---|
| 0 | **Upload & Ingest** | canonical Parquet per table + `00_ingest_report.json` |
| 1 | **Schema & Profiling** | `01_profiling_pack.json` (types, stats, mined dependencies) |
| 2 | **Data Health** | `02_pre_existing_issues.json` (data-health detectors) |
| 3 | **Column Roles** | `03_column_role_manifest.json` |
| 4 | **Rule Synthesis (L0)** | `04_rule_catalog_L0.json` (foundational rules) |
| 5 | **Contextual Rule Mining (L2)** | `07_rule_catalog_L2.json` (LLM-assisted rules) |
| 6 | **Human Review** | `07_l2_sealed_rule_pack.json` (approved, sealed rules) |
| 7 | **Rule Execution** | `08_violation_report.json` (per-rule pass/fail + samples) |
| 8 | **Export** | rules (JSON/CSV/SQL) + violation report, as a `.zip` bundle |

Every rule carries an executable `formal_predicate` (a boolean assertion that *holds for valid
rows*) and a `natural_language` description. Stage 1's L1 dependency mining is **symbolic** —
Desbordante over the table, not a model; stage 5 is the only neural stage.

---

## Rule execution engine

`verity_builder/execution/` runs a sealed rule pack against the run's tables and returns a verdict
(`PASS` / `FAIL` / `NOT_EXECUTABLE` / `ERROR`) per rule, with violation counts and sample offending
rows.

```python
from pathlib import Path
from verity_builder.execution.engine import run_and_save

report = run_and_save(Path("runs/<run_id>"), seed=42)
print(report.counts_by_status, report.total_violations)
```

Dispatch is by predicate form:

- **Row-level** (`col IS NOT NULL`, ranges, `IN (...)`, `a <= b`, sign, dates) — evaluated with
  DuckDB, with a pandas fallback for L2 pandas-style predicates.
- **Aggregate** — uniqueness (`COUNT(*) = COUNT(DISTINCT …)`), cardinality, near-not-null.
- **Relational** — functional dependency (`FD({lhs} → rhs)`), referential integrity
  (`EVERY t.fk IN (SELECT pk FROM parent)`).
- **Temporal macros** — `MONOTONIC`, `CALENDAR_ALIGNED`.

A predicate that cannot be turned into an executable check is reported `NOT_EXECUTABLE` and never
aborts the run.

---

## Reproducing the paper

The paper evaluates 12 completed expert reviews. [analysis/README.md](analysis/README.md) maps each
table in the paper to the script that computes it from a folder of runs.

| Paper | How it was produced |
|---|---|
| Tables 2 to 7 and 16 to 25, and the statistics in Sections 8.1 to 8.3 | `analysis/` scripts over the 12 runs; see [analysis/README.md](analysis/README.md) |
| Figures 3 to 5 | Screenshots of the review workspace on the Stroke run |

Settings:

- **Stage 5 model and audit drafts per candidate:** set the model with `VERITY_L2_ORACLE_MODEL`
  and the number of drafts with the `n_self_consistency` field in the stage 5 settings on the
  pipeline screen. The code defaults are `Qwen/Qwen3.5-397B-A17B` and 15 drafts with early stopping.
- **Embedding model:** `all-MiniLM-L6-v2`, pinned to the revision the runs used.
- **Libraries:** `uv.lock` resolves to the versions the runs recorded (pandas 3.0.3, pyarrow 24.0.0).
- **Seed:** 42.

---

## Project layout

```
run_verity_web.py    # the entry point
verity_web/          # the review workspace (Flask): routes, templates, SVG charts
  adapters.py        #   artefacts → candidates, evidence, audit steps
  reviewlog.py       #   append-only review log — the source of truth
  seal.py            #   blocking list, manifest, sealed pack
  pipeline.py        #   stages 0–8, run in background threads
verity_builder/      # the pipeline library
  core/              #   artefact repository, snapshotting, determinism, versioning
  ingest/            #   stage 0 — file ingestion → canonical Parquet
  profiling/         #   stage 1 — structural/distributional/temporal + level1/ mining
  masking/           #   stage 2 — data-health detectors
  roles/             #   stage 3 — column role classification
  rules/             #   stage 4 — L0 rule catalog
  level2/            #   stage 5 — LLM-assisted contextual rule synthesis
  execution/         #   stage 7 — rule execution engine
  export/            #   stage 8 — instance bundle
analysis/            # scripts that compute the paper's tables from a folder of runs
tests/               # tests that run without an API key
runs/                # pipeline artefacts, one directory per run (gitignored)
```

---

## Development

```bash
make setup     # install with the development tools and the git hooks
make check     # ruff, pyright and file hygiene hooks, then the tests
```

The tests need no API key. [AGENTS.md](AGENTS.md) lists the rules for contributors.

## Citation

```bibtex
@inproceedings{saxena2027verity,
  title     = {{VERITY}: Human-{VERified} Rules for Tabular Data {IntegrITY}},
  author    = {Saxena, Krati and Sarmah, Bhaskarjit and Pasquali, Stefano},
  booktitle = {Proceedings of the 32nd International Conference on Intelligent User Interfaces (IUI '27)},
  year      = {2027},
  address   = {Helsinki, Finland},
  publisher = {ACM}
}
```

## Licence

The code is released under the [Apache License 2.0](LICENSE). The bundled fonts in
`verity_web/static/fonts/` are under the SIL Open Font License; their licence texts sit beside them.
