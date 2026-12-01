# VERITY review workspace

A mixed-initiative interface for curating, verifying, editing, and **sealing** executable
data-quality rules — the interface the ACM IUI 2027 paper is about. It drives the pipeline in
`verity_builder/` and reviews the artefacts it writes under `runs/<run_id>/`.

```
python run_verity_web.py                  # http://127.0.0.1:5001
python run_verity_web.py --demo           # stub formalisation with recorded responses
```

## What is where

| Screen | Concept | Route |
|---|---|---|
| Run picker + upload | — | `/`, `POST /ingest` |
| Pipeline, stage seal strip, live progress | — | `/run/<id>/pipeline` |
| **Symbolic analytics** — stages 1–4 | — | `/run/<id>/symbolic` |
| **Neuro analytics** — stage 5 (L2) | — | `/run/<id>/neuro` |
| **Column dossier** — one column across every stage | — | `/run/<id>/columns?column=…` |
| **Review workspace** — the Ledger, handback note, resume banner | 1a | `/run/<id>` |
| **Inspection** — the 8-step audit trace | 1b | `/run/<id>/inspect/<rule>` |
| **Provenance field** — every candidate | 1d | `…/inspect/<rule>?view=field` |
| Evidence table — the accessible path to the same six sources | — | `…?view=table` |
| **Authoring** — request → diff → preview → approve gate | — | `/run/<id>/author/<rule>` |
| **Seal, reopen, version history** | — | `/run/<id>/seal` |
| **Triage bench** — one candidate at a time, keyboard verdicts | 1c | `/run/<id>/bench` |
| **Co-review session** — author a rule in conversation | 1e | `/run/<id>/session` |

Every screen is reachable from every screen via the header nav, and none is behind a flag. The
provenance field is offered for every candidate: the six evidence sources exist for all of them, and
`direction` simply reads `—` where the signal relates no two columns.

Selection, lane switch, trace step, and graph node swap an HTML fragment in place
(`_apparatus`, `_step`, `_node`) — no page reload, no scroll jump. `lane`, `rule`, `step`, and
`node` mirror into the query string, so any figure state is reproducible from a URL.

## The co-review session (1e)

`/run/<id>/session` is where a rule is authored in conversation. You say what you want, the
assistant drafts an executable form, and you iterate — a follow-up builds on the live draft, not on
the originally mined rule. `?rule=new` starts a rule from nothing.

Two properties make it honest rather than a chat veneer:

- **The transcript is the review log**, scoped to the focused rule. Every turn corresponds to a
  recorded event, so the conversation cannot claim anything the audit trail does not contain.
- **Language never commits.** Talking produces a draft; the artefact pane on the right is what
  commits, and its approve gate stays blocked until a preview has run on the current revision. If
  the assistant drafts something you dislike, every field in that pane — and the predicate itself —
  is directly editable, and the composer and pane post to the same endpoints.

## Modules

| File | Responsibility |
|---|---|
| `adapters.py` | Artefacts → the design's Candidate / EvidenceRef / AuditStep contract |
| `session.py` | The transcript, built from the review log; composer suggestions |
| `analytics.py` | Artefacts → the symbolic / neuro sections and the column dossier |
| `charts.py` | Server-rendered SVG marks — no charting library, no external requests |
| `structured.py` | The five structured fields; also applies a field edit **to the predicate** |
| `reviewlog.py` | Append-only `review_log.jsonl`, its reduction to state, versioned seals |
| `preview.py` | One-rule violation preview through `execution.engine.execute_rule` |
| `authoring.py` | NL request → draft, word-level NL diff, structured diff |
| `seal.py` | Assembly, blocking list, manifest, and the byte-compatible sealed pack |
| `pipeline.py` | Stages 0–8 through their existing library entry points, via `bg_task` |
| `stages.py` | Per-stage state: not started / running / sealed / invalidated / failed |

## Three things the pipeline does not store

The adapter derives these, and each carries an honesty constraint the paper depends on.

**`lane_reasons` are required.** Re-evaluated from `taxonomy.derive_lane`'s branches, so the
sentences describe the policy that actually produced the lane. A candidate with no explicable cause
renders the literal `no routing reason recorded` — never a blank. A silent lane assignment is the
failure mode the paper argues against.

**Draft agreement is a count, never a percentage.** The review entry stores per-step agreement as
floats; the real counts come from the Tab-CoT record, one entry per draft, by counting drafts that
reached the modal conclusion. Only two renderings are permitted: `{n} of {m} drafts agree` and the
tick row. The word *confidence* appears nowhere. A run with two drafts shows two ticks, which is correct,
not a truncation.

**The five structured fields are derived from the predicate, always.** Editing a field rewrites the
predicate by substitution, and refuses when substitution would be ambiguous. A field reading
`55` while the engine runs `<= 60` would be exactly the formalization gap this interface exists to
close, so that state is unreachable.

Evidence nodes are five real ones plus a conditional: `profile`, `dependency`, `examples`,
`drafts`, `prior_run` (only on a cross-run memory hit), and `documentation` **only when the run
carries human notes**. An absent source is absent, not mocked.

## The gate

`draft → formalization pending → preview available → reviewer approved`, with `blocked` when a
preview failed. `Approve executable form` is disabled — labelled `(blocked)`, `aria-disabled`, with
the reason in adjacent text — until a preview has run against the *current* predicate version. Any
edit bumps the version and clears the preview. Enforced server-side, not only in the template.

## Persistence

`runs/<id>/review_log.jsonl` is the source of truth, appended one event per action. Read-only
events (`select`, `open_evidence`, `open_step`, `open_node`) are logged because which steps a
reviewer opens before acting is a behavioural measure — and are ignored by the reducer, so opening
evidence can never change a rule.

`runs/<id>/review_seals/<n>_seal.json` holds the manifest and predicate hashes for version history
and rule-level diffs. `07_l2_sealed_rule_pack.json` is written in the shape stages 7–8 read, so
Rule Execution and Export keep working: a preview and a post-seal run agree exactly (verified: 33
flagged both times on an edited rule).

## Environment

| Variable | Effect |
|---|---|
| `VERITY_RUNS_ROOT` | Work against a copy of `runs/` — useful for a study session |
| `VERITY_DEMO` | Recorded formalisations only (`--demo`) |
| `VERITY_LLM_API_KEY` | Needed for L2 mining and live NL authoring; nothing else |
| `VERITY_ACTOR` | Name recorded as the actor in the review log |

Without a key, everything except stage 5 and live NL drafting still works — including assembling
the candidate list, which reads the stored drafts and makes zero oracle calls.

## Figures

Capture at 1440×900 at 2× DPR in a plain window. There is no dark mode and no theme switch: one
appearance means one canonical figure. Deep-link each figure's state and record the URL.

## Known limits

- `authoring._Adapter` duplicates `verity_builder.level2.runner.ProductionLLMAdapter`: the authoring
  pane needs a per-request adapter, the stage runner a per-run one. If the injected-LLM contract
  changes, change both.
- Single-reviewer. Multi-reviewer disagreement is a first-class phenomenon in the paper but is not
  implemented; do not present it as if it were.
- `bg_task` tracks liveness in-process, so a stage that was running when the server restarted is
  reported `failed` ("Task ended unexpectedly") rather than resumed. That is the honest reading —
  the thread is gone — and the stage can be re-run.

## Analytics, and provenance that reaches back

Two readings of the same run, both reachable from the header and from the pipeline screen:

- **Symbolic** (`/symbolic`, stages 1–4) — completeness, cardinality, inferred semantic types,
  data-health detectors, column roles, mined dependencies with support and contradicting groups,
  and the L0 catalogue. Note the boundary: **L1 dependency mining is symbolic** and lives in stage
  1 — it is Desbordante over the table, not a model. The neuro part is stage 5 alone.
- **Neuro** (`/neuro`, stage 5) — the inferred domain, the context budget each candidate was
  audited from and what was trimmed to fit, **mean draft agreement at each of the eight audit
  steps** across the whole run, the lane routing and the three judgements behind it, the two
  assistive scores, and where the time went.

**The dossier is the provenance link.** Inspecting a rule gives it a `Columns` tab, and every
column it constrains gets one panel carrying that column's stage-1 profile and distribution,
stage-2 detector flags, stage-3 role and applicable rule types, stage-1/L1 dependencies it takes
part in (with its role — *determines* or *determined by*), stage-4 L0 rules over it, and every
stage-5 candidate that constrains it with its lane. So "what does the pipeline know about
`columnX`?" has one answer in one place.

### Charts

`charts.py` renders SVG server-side: no library, no CDN, and the design tokens directly. The
palette constraint drives the form — this system has two functional accents on paper neutrals and
forbids decorative hue, so magnitude is a **single neutral series**, `judgment` marks an adverse
value (and always carries a label, never colour alone), and `exec` marks something the engine can
run. The `exec`/`judgment` pair was checked with the palette validator: ΔE 15.5 protan, 20.1 normal
vision — both above the CVD and normal-vision floors. Every chart's numbers also appear as text
beside it, so nothing is gated behind reading a mark.

### Progress

A stage that reports a count ("47 of 105") gets a **real bar**; one that only names a phase gets a
named indeterminate sweep. The fraction is never invented — stage 5, the long one, emits counts, so
that is where the bar appears. The strip polls every 2s and updates the bar, elapsed time, sub-step,
and log tail in place, reloading only when a stage's state actually changes.
