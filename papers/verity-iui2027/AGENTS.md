# AGENTS.md

Rules for contributors and coding agents working in this repository. It holds
the public code of the VERITY paper (IUI '27): the review workspace, the
pipeline behind it, and the scripts that compute the paper's tables.

## Commands

- Install: `uv sync --all-groups`, then `uv run pre-commit install`.
- Test: `uv run pytest`. No API key is needed.
- All hooks (ruff, pyright, file hygiene): `uv run pre-commit run --all-files`.
- Both: `make check`.
- Start the app: `make run`, or `uv run python run_verity_web.py`.

## Layout

- `verity_builder/`: the pipeline (ingest, profiling, masking, roles, L0 rules,
  L2 contextual mining, execution, export).
- `verity_web/`: the Flask review workspace. `verity_web/config.py` reads every
  setting from the environment.
- `analysis/`: scripts that compute the paper's tables from a folder of runs.
- `tests/`: tests that run without a model.

## Invariants

- **The method does not change.** Prompts, thresholds, scoring, the Level 2
  defaults in `Level2Config` and the pinned versions in `uv.lock` are what
  produced the paper's runs. A refactor keeps outputs byte for byte; check it
  by running stages 0 to 4 and the analysis scripts before and after.
- **Every model call goes through `verity_builder/llm/client.py`.** No other
  module imports a provider SDK or sends HTTP requests to a model.
- **No secrets, internal references or personal paths** in code, fixtures or
  documentation. Every environment variable the code reads is listed in
  `.env.example`.
- Do not edit `uv.lock` by hand; change `pyproject.toml` and run `uv lock`.
  `[tool.uv] exclude-newer` keeps the resolution at the paper's environment.
- Runs, uploads, exports and the artefact database are not committed.

## Code

- Every Python file starts with the SPDX header:
  `# SPDX-FileCopyrightText: <year> Domyn` and
  `# SPDX-License-Identifier: Apache-2.0`.
- Type hints on every new signature. Google-style docstrings on new public
  functions and classes. Some older modules are exempt from a few lint rules;
  `pyproject.toml` lists them with the reason.
- Errors fail loudly and say what to fix. No bare `except`, no API failure
  silently turned into an empty result.

## Comments

- Default to no comment. A comment carries what the code cannot: a constraint,
  a unit, a non-obvious consequence, the reason an obvious approach was
  rejected.
- No history: nothing like "now", "previously", "fixed", change ids or notes on
  what was tried first. That belongs in the commit message.
- No pointers to documents or sections that are not in this repository.
- No commented-out code and no `TODO` without an issue link.

## Commits and pull requests

- Branches `<type>/<description>`, and Conventional Commit messages and PR
  titles (`fix(scoring): handle empty answers`); CI checks both.
- One concern per pull request. CI runs the tests and every hook.
