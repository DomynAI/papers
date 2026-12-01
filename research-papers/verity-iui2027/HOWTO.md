# HOWTO — Running the VERITY review workspace

Every step to get from a clean checkout to a sealed rule pack. The workspace (the Flask app at
`verity_web/`) both drives the pipeline and reviews its output; `run_verity_web.py` is the only
entry point.

---

## Prerequisites

- [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13 (developed against 3.11.13)
- A browser. The design targets 1440×900; narrower windows work, below 960px verdict controls hide.
- An LLM API key **only** for two things: stage 5 contextual rule mining, and drafting a rule from
  natural language. Triage, inspection, previews, and sealing all work without one.

---

## 1. Install

```bash
uv sync --locked
```

That installs everything at the versions in `uv.lock`: Flask, the profiling and mining stack, and
the execution engine. Prefix the commands below with `uv run`, or activate `.venv` first.

---

## 2. Configure the LLM (optional)

Either export the variables, or put them in a `.env` file in the **project root** — both work, and
an exported variable wins over the file:

```env
VERITY_LLM_API_KEY=your_api_key_here
VERITY_LLM_BASE_URL=http://localhost:8000/v1
VERITY_L2_ORACLE_MODEL=Qwen/Qwen3.5-397B-A17B
```

See [LLM_CONFIG.md](LLM_CONFIG.md) for gateway details.

Without a key the app still runs. Stage 5 shows `needs VERITY_LLM_API_KEY` on its Run button, and
the authoring pane says so plainly instead of failing silently — you can still author predicates by
hand, preview them, and seal.

---

## 3. Start the app

```bash
python run_verity_web.py
```

Open **http://127.0.0.1:5001**.

| Flag | Effect |
|---|---|
| `--port 5057` | Serve on another port |
| `--host 0.0.0.0` | Expose on the network (no auth — local or trusted networks only) |
| `--demo` | Use only recorded formalisations, so authoring is deterministic offline |
| `--debug` | Flask debug mode and auto-reload |

---

## 4. Get a run with candidates in it

The workspace reviews candidates, so a run needs to have reached stage 5. Two ways in:

### (a) You already have runs on disk

Open `/` — every run with an ingest report is listed. A run showing a candidate count has a
**Review** button. That is the fast path, and it is what the paper's study protocol assumes:
precompute the pipeline, review it live.

### (b) Drive the pipeline from this app

1. On `/`, choose a file (`.csv`, `.parquet`, `.ndjson`, `.jsonl`, `.xlsx`, `.zip`), set the seed,
   and click **Ingest**. You land on the pipeline screen.
2. Run the stages in order — each Run button is disabled with the reason until its inputs exist:

   | Stage | Needs | Notes |
   |---|---|---|
   | 1 Schema & profiling | ingest | Minutes on a wide table; dependency mining is the slow part |
   | 2 Data health | stage 1 | |
   | 3 Column roles | stage 1 | |
   | 4 Rule synthesis (L0) | stage 3 | |
   | 5 Contextual rule mining (L2) | stage 4 | **Needs the API key.** The long one |
   | 6 Human review | stage 5 | Assembles the candidate list; **zero oracle calls** |
   | 7 Rule execution | a sealed pack | Runs the pack you sealed |

3. Stages run in background threads, and the screen never sits still while they do. An overall bar
   shows how many stages are sealed; each running stage shows its named sub-step, an elapsed timer,
   and a live log tail. A stage that reports a count ("47 of 105" — stage 5, the long one) gets a
   **real progress bar**; a stage that only names a phase gets a moving sweep instead, because a
   fabricated percentage would be worse than none. The strip polls every 2s and updates in place,
   reloading only when a stage actually changes state — so you can navigate away and come back.
4. When stage 6 finishes, click **Review**.

> A stage that was mid-run when the server restarted is reported `failed`
> ("Task ended unexpectedly") rather than silently resumed — the thread is genuinely gone. Re-run it.

Run identity is `sha256(file, seed, pipeline_version)`, so re-ingesting the same file at the same
seed resolves to the same run directory rather than duplicating it.

---

## 5. Review, screen by screen

### The workspace — `/run/<run_id>`

The assistant's handback note sits at the top: what it did, what it could not settle, what it is
**not** asking for. Below it, three columns.

- **Contents rail** — the three lanes with counts. The active lane is the bold one. Progress shows
  how many candidates are resolved and how many items block sealing.
- **Reading column** — candidates as numbered propositions, least-settled first. Each row carries the
  rule id, family, the routing mark ("formalization contested across drafts"), and one square per
  self-consistency draft.
- **Margin apparatus** — four numbered notes on the selected candidate: the evidence that made it
  exist, why this lane, what the drafts disagreed about, and a caution. The predicate sits at the
  bottom, marked provisional.

Clicking a row swaps the apparatus in place — no page reload, no scroll jump.

**Act on the selection** with the footer buttons or the keyboard:

| Key | Action |
|---|---|
| `↑` `↓` | Move the selection |
| `→` | Open inspection |
| `K` / `R` / `M` | Keep / Reject / Modify |
| `J` | Move to Needs judgment (how you promote a suppressed candidate) |
| `1`–`8` | Jump to a trace step, in inspection |
| shift + enter | Open evidence |
| `Esc` | Close panels |

Keep and Reject advance to the next unresolved candidate in the lane.

### Inspection — `/run/<id>/inspect/<rule_id>`

Four tabs:

- **Audit trace** — the eight Tab-CoT steps as stations on a rail. Stations where the drafts
  diverged are marked before you click anything. Each station shows the sub-question, the assistant's
  process text, the *symbolic evidence that step consulted*, and one card per draft tagged
  `AGREED` / `DISSENTED`.
- **Provenance field** — available for every candidate. Every source that bears on the rule as a
  node: solid links support, dashed links object, faint links are stale. Click a node for its facts,
  its artefact id, and what it cannot establish. For a single-column rule the centre node shows the
  column and `direction` reads `—`, because the signal relates no two columns.
- **Columns** — the per-column dossier: everything every stage recorded about the columns this rule
  constrains. See below.
- **Evidence table** — the same six sources as an accessible table. This is the screen-reader path;
  the graph is never the only route to the information.

Above the tabs, the rule's **structured form** — columns, operator, direction, threshold, negation,
scope. A field the predicate does not state shows `—`; it is not guessed. A field the drafts
disagreed about is marked.

### Authoring — Modify, or `/run/<id>/author/new` to add

1. **Request** — say what you intend in plain language. **Draft executable form** asks the assistant
   (one oracle call).
2. **Statement** — a word-level diff, old in grey with strikethrough, new with the changes marked.
3. **Structured form** — the five fields, each editable. Editing one *rewrites the predicate*, so
   what you see and what the engine runs cannot diverge. Structural changes (columns, scope,
   negation) are refused with a message pointing you at the predicate, which you can always edit
   directly.
4. **Preview** — executes the predicate against the snapshot. You get the flagged-row count, the
   percentage *of rows*, a distribution sparkline, up to 5 example rows with the true total, and the
   execution provenance. Cautions appear under it: zero rows proves only that this snapshot has no
   violation; over 20% may mean a data problem or a wrong rule; a failure shows the engine's error
   verbatim.
5. **Approve executable form** — disabled, and labelled `(blocked)`, until a preview has run against
   *this* predicate version. Any edit clears the preview and re-blocks it.

### Analytics — `/run/<id>/symbolic` and `/run/<id>/neuro`

Two readings of the same run, reachable from the header and from the pipeline screen.

**Symbolic — stages 1–4.** What deterministic profiling and mining measured, with no model
involved: completeness and cardinality per column, inferred semantic types, what each data-health
detector flagged, column roles and the rule types they permit, mined dependencies by family with
their support and contradicting groups, and the L0 catalogue. A table of the strongest dependencies
sits at the bottom, because support and conflict read better together than as more bars.

> The boundary is worth knowing: **L1 dependency mining is symbolic** and runs inside stage 1 — it
> is Desbordante over the table, not a model. The neuro half is stage 5 alone.

**Neuro — stage 5 (L2).** What the assistant did with those signals: the domain it inferred, the
context budget each candidate was audited from and what was trimmed to fit it, **mean draft
agreement at each of the eight audit steps** over the whole run (the weakest step is marked — in
the seeded run that is Cross-check at 0.61 while Direction is a perfect 1.0), how candidates were
routed and the three judgements behind it, the two assistive scores, and where the wall-clock went.

Every chart's numbers are also printed as text beside it, every block names the artefact it read,
and a block whose artefact is missing says so rather than drawing an empty chart.

### Column dossiers — `/run/<id>/columns`, and the `Columns` tab on any rule

The dossier is how provenance reaches back past stage 5. Open a rule's **Columns** tab and each
column it constrains gets a panel with:

| Stage | What you see |
|---|---|
| 1 · profile | type, null rate, distinct count, candidate-key status, and the numeric spread or the most frequent values |
| 2 · data health | how many cells detectors flagged in this column, and which detectors |
| 3 · role | the assigned role and the rule types it permits |
| 1 · L1 | every mined dependency the column takes part in, and whether it *determines* or is *determined by* — with support and contradicting groups |
| 4 · L0 | the foundational rules written over it |
| 5–6 · candidates | every candidate constraining it, with its lane, and a link to inspect it |

So while reviewing a rule about `work_type`, everything the pipeline knows about `work_type` is one
click away — and `/run/<id>/columns?column=work_type` is the same view standalone.

### Seal — `/run/<id>/seal`

Counts of kept / modified / added / rejected, then the **blocking list**: every unresolved
candidate, failed or stale preview, and edited-but-unapproved rule, each with a link back to it.
While that list is non-empty the confirm button is disabled and says why.

Suppressed candidates need no verdict — leaving them suppressed *is* the decision, and they stay
promotable.

When it is empty: **Seal … → Confirm seal** (two deliberate clicks). Sealing writes
`07_l2_sealed_rule_pack.json`, a numbered seal under `review_seals/`, and records your verdicts into
cross-run memory, where they become the next run's defaults. The workspace then reads
`sealed — read-only`, with **Reopen as new version** and **Run the sealed pack**.

### Triage bench — `/run/<id>/bench`

One candidate at working size: the statement, the draft-agreement count, the reason chips, the
predicate and its preview, and keyboard verdicts. Reachable from **Bench** in the header on any
screen, and `?lane=` picks which lane it walks.

It is also the VERITY condition for the comparative study — because exactly one candidate is on
screen, every participant meets a planted decoy under identical conditions.

### Co-review session — `/run/<id>/session`

Author a rule in conversation. Reachable from **Session** in the header, or from the apparatus of
any selected candidate; `?rule=<id>` focuses one rule and `?rule=new` starts one from nothing.

- **Left, the transcript.** The assistant's handback, then every recorded move on this rule. It is
  the review log read as a conversation — it cannot say anything the log does not contain.
- **The composer.** Type what you want ("tighten the upper bound to 60"), press **Send**, and the
  assistant drafts an executable form. A follow-up ("actually make it 50") builds on the live draft,
  not on the originally mined rule. Suggestions fill the box; they never send on your behalf.
- **Right, the artefact pane.** This is the only thing that commits. The five structured fields and
  the predicate are **directly editable** here, so when the assistant drafts something you dislike
  you fix it yourself rather than arguing with it. Preview and the approve gate behave exactly as in
  the authoring screen, because they are the same endpoints.

---

## 6. What gets written

Under `runs/<run_id>/`:

| Path | What it is |
|---|---|
| `review_log.jsonl` | Append-only, one event per action. **The source of truth.** |
| `review_seals/NNN_seal.json` | A numbered seal: manifest, predicate hashes, counts |
| `07_l2_sealed_rule_pack.json` | The pack, in the shape stages 7–8 already read |
| `l2_review_memory.json` | Cross-run verdicts, updated on seal |
| `.web_exec/` | Scratch copies used for previews; safe to delete |

Session state is a cache of the log, never the reverse. Kill the server mid-review, restart, and
every verdict, draft, and approval is still there — that is what makes the resumability claim real.

Read-only events (`select`, `open_evidence`, `open_step`, `open_node`) are logged because which steps
a reviewer opens before acting is a measurement — and they never change a rule's state.

---

## 7. Verifying it works

Run these from the **project root**, with `<run_id>` replaced by a run that has a sealed pack and a
violation report.

```bash
# 1. A preview must agree with the execution engine on the same rules.
python - <<'PY'
import json
from verity_web import preview
RID = "<run_id>"
report = json.load(open(f"runs/{RID}/08_violation_report.json"))
sealed = json.load(open(f"runs/{RID}/07_l2_sealed_rule_pack.json"))
want = {v["rule_id"]: v for v in report["verdicts"]}
ok = sum(preview.run_preview(RID, r)["n_flagged"] == want[r["rule_id"]]["n_violations"]
         for r in sealed["rules"] if r["rule_id"] in want)
print(f"preview matches the report on {ok}/{len(want)} rules")
PY

# 2. Every candidate must have a lane reason and a caution on every evidence ref.
python - <<'PY'
from verity_web import adapters
ws = adapters.load_workspace("<run_id>")
print("lane counts:", ws.counts, "of", len(ws.candidates))
print("blank reasons:", sum(1 for c in ws.candidates if not c.lane_reasons))
print("blank cautions:", sum(1 for c in ws.candidates for e in c.evidence if not e.caution))
PY

# 3. Resumability: the state must rebuild from the log alone, in a fresh process.
python -c "from verity_web import reviewlog; s=reviewlog.reduce_state('<run_id>'); \
print(s.n_events,'events |',len(s.actions),'verdicts | sealed:',s.sealed)"

# 4. Export must produce a self-contained bundle for a sealed run.
python - <<'PY'
import io, json, zipfile
from pathlib import Path
from verity_builder.export import build_zip
RID = "<run_id>"
run_dir = Path(f"runs/{RID}")
sealed = json.loads((run_dir / "07_l2_sealed_rule_pack.json").read_text())
names = zipfile.ZipFile(io.BytesIO(build_zip(run_dir, sealed, None))).namelist()
print(len(names), "bundle members; checksums.txt present:", "checksums.txt" in names)
PY
```

---

## 8. Capturing figures for the paper

- 1440×900, 2× device pixel ratio, plain browser window. There is no dark mode and no theme switch:
  one appearance means one canonical figure.
- `lane`, `rule`, `step`, and `node` live in the query string, so every figure's exact state is a
  URL you can record and re-shoot:

  ```
  /run/<id>?lane=NEEDS_JUDGMENT&rule=R-L2-…-070
  /run/<id>/inspect/R-L2-…-070?step=3
  /run/<id>/inspect/R-L2-…-070?view=field&node=prior_run
  ```

- For a demo: precompute stages 0–5, run with `--demo` so authoring replays recorded responses, and
  work against a copy via `VERITY_RUNS_ROOT` so the pristine run survives.

---

## 9. Configuration reference

| Variable | Default | Effect |
|---|---|---|
| `VERITY_LLM_API_KEY` | — | Needed for stage 5 and live NL drafting; nothing else |
| `VERITY_LLM_BASE_URL` | `http://localhost:8000/v1` | Gateway URL |
| `VERITY_L2_ORACLE_MODEL` | `Qwen/Qwen3.5-397B-A17B` | Oracle model for L2 and authoring |
| `VERITY_L2_MAX_WORKERS` | `8` | Oracle concurrency in stage 5 |
| `VERITY_RUNS_ROOT` | `<project>/runs` | Work against a copy of the runs |
| `VERITY_DEMO` | off | Same as `--demo` |
| `VERITY_ACTOR` | `reviewer` | Name recorded as the actor in the review log |
| `VERITY_SEED` | `42` | Default seed for ingest and execution |
| `VERITY_UPLOAD_DIR` | `<project>/uploads` | Where uploaded files are written |
| `VERITY_EXPORT_DIR` | `<project>/exports` | Where export bundles are written |
| `VERITY_DB_URL` | `sqlite:///verity_builder.db` | Artefact registry; a relative SQLite path is relative to the folder the app starts in |

---

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `/` lists nothing | No run directory has `00_ingest_report.json`. Ingest a file, or check `VERITY_RUNS_ROOT`. |
| A run has no **Review** button | It has no candidate list. Run stage 6 on the pipeline screen. |
| "No oracle API key is configured" | Set `VERITY_LLM_API_KEY` in the shell or project-root `.env`, then restart. Everything except stage 5 and live drafting still works without it. |
| Stage 5 Run button disabled | Same cause; the reason is printed beside the button. |
| A stage says `failed` after a restart | Background threads do not survive the process. Re-run it. |
| A stage says `invalidated` | It was built by a different pipeline version, or its upstream changed. The banner names which. Re-run from that stage. |
| Approve stays `(blocked)` | No preview has run against the current predicate version. Click **Preview**. Any edit re-blocks it by design. |
| Seal stays `(blocked)` | The blocking list above it names every reason, with a link back to each candidate. |
| Preview says `NOT_EXECUTABLE` | The rule has no predicate, or an aggregate form the row-level engine cannot run. Not a crash — the rule is documentation, and it cannot be approved. |
| Port already in use | `python run_verity_web.py --port 5057` |
| Stage 1 aborts with `OMP: Error #15` (macOS) | Two OpenMP runtimes are installed in the environment, usually from mixing conda and pip packages. Reinstall into a clean environment with `uv sync --locked`. As a local workaround only, start the app with `KMP_DUPLICATE_LIB_OK=TRUE`; OpenMP warns that this can silently give wrong results. |
