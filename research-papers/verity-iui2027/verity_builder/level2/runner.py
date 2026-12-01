# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Stage 5 runner — drive Level 2 synthesis and register what it produced.

Wraps :func:`verity_builder.level2.synthesize_level2` with the two concerns the
engine itself does not own:

* **Artefact registration.** The catalogs and meta the engine writes, and any
  human-review document already in the run directory, are sealed into the artefact
  repository, and the catalogs are enriched with ``executable_sql`` so Stage 7 can
  run them.
* **Stream rollback.** A failed run must not leave half-written stream documents
  behind, because a later stage would read them as complete. The pre-run bytes
  are restored and the traceback is handed back to the caller.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from verity_builder.core.artifacts import ArtifactConflict, ArtifactRepository
from verity_builder.execution.sql_gen import enrich_catalog_file
from verity_builder.level2 import synthesize_level2
from verity_builder.level2.schemas import (
    ARTEFACT_RULE_CATALOG_L2,
    ARTEFACT_RULE_CATALOG_L2_CONJECTURED,
    Level2Config,
)
from verity_builder.llm.client import LLMClient

if TYPE_CHECKING:
    from verity_builder.level2.schemas import LLMAdapter

#: Run-dir artefact -> artefact-repository schema version.
_L2_ARTEFACTS: list[tuple[str, str]] = [
    ("07_rule_catalog_L2.json", "rule_catalog_L2/1.0"),
    ("07_rule_catalog_L2_conjectured.json", "rule_catalog_L2_conjectured/1.0"),
    ("07_l2_meta.json", "l2_meta/1.0"),
    ("07_l2_human_review.json", "l2_human_review/1.0"),
]

#: Stream documents the engine rewrites; reverted wholesale if the run fails.
STREAM_FILES: tuple[str, ...] = ("06_stream1.json", "06_stream2.json", "06_stream3.json")


class ProductionLLMAdapter:
    """Satisfies the Level 2 injected-LLM contract on top of :class:`LLMClient`."""

    def __init__(self, client: LLMClient, *, default_temperature: float = 0.7):
        """Wrap ``client``; ``default_temperature`` applies when a call passes ``temperature=None``."""
        self._client = client
        self._default_temperature = default_temperature

    def complete(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        reasoning: str,
        max_tokens: int,
    ) -> str:
        """Return one completion; ``reasoning`` is accepted for the protocol and not sent."""
        del reasoning
        return self._client.complete(
            prompt,
            model=model,
            temperature=temperature if temperature is not None else self._default_temperature,
            max_tokens=max_tokens,
        )

    def complete_n(
        self,
        prompt: str,
        *,
        n: int,
        model: str,
        temperature: float,
        reasoning: str,
        max_tokens: int,
    ) -> list[str]:
        """Collapse n self-consistency runs into one gateway request.

        Used when ``gateway_supports_n`` is enabled. Delegates to the client's n-sampling,
        which itself falls back to sequential calls if the gateway rejects ``n``.
        """
        del reasoning
        return self._client.complete_n(
            prompt,
            n=n,
            model=model,
            temperature=temperature if temperature is not None else self._default_temperature,
            max_tokens=max_tokens,
        )


def _register_l2_outputs(run_id: str, run_dir: Path, repo: ArtifactRepository) -> None:
    for name, schema_version in _L2_ARTEFACTS:
        path = Path(run_dir) / name
        if not path.exists():
            continue
        try:
            repo.put(run_id, "stage_l2", name, path.read_bytes(), schema_version=schema_version)
        except ArtifactConflict:
            pass


def _enrich_l2_catalogs(run_dir: Path, repo: ArtifactRepository | None = None) -> int:
    """Enrich both L2 catalog files with executable_sql fields after synthesis.

    Idempotent — rules that already have executable_sql are skipped.
    Returns total number of rules enriched.
    """
    run_path = Path(run_dir)
    total = 0
    catalog_files = [
        (ARTEFACT_RULE_CATALOG_L2, "rule_catalog_L2/1.0"),
        (ARTEFACT_RULE_CATALOG_L2_CONJECTURED, "rule_catalog_L2_conjectured/1.0"),
    ]
    for name, schema_version in catalog_files:
        path = run_path / name
        n = enrich_catalog_file(path)
        total += n
        if n and repo is not None:
            run_id = run_path.name
            try:
                repo.put(run_id, "stage_l2", name, path.read_bytes(), schema_version=schema_version)
            except ArtifactConflict:
                repo.delete_artifact(run_id, "stage_l2", name)
                repo.put(run_id, "stage_l2", name, path.read_bytes(), schema_version=schema_version)
    return total


def run_level2_synthesis(
    run_dir: Path,
    *,
    seed: int,
    version: str,
    config: Level2Config,
    llm: LLMAdapter,
    repo: ArtifactRepository,
    on_event: Callable[[dict], None] | None = None,
    domain_override: str | None = None,
    human_notes: str | None = None,
) -> tuple[dict | None, str | None]:
    """Run the engine, returning ``(result, error_traceback)``.

    On success ``error_traceback`` is ``None``. On failure the streams are
    reverted to their pre-run bytes and the full traceback string is returned so
    the caller can surface it rather than swallowing it into a transient flash.
    """
    run_path = Path(run_dir)
    existing_streams = {name: (run_path / name).read_bytes() for name in STREAM_FILES if (run_path / name).exists()}
    try:
        result = synthesize_level2(
            run_path,
            seed=seed,
            version=version,
            config=config,
            llm=llm,
            on_event=on_event,
            domain_override=domain_override,
            human_notes=human_notes,
        )
        _register_l2_outputs(run_path.name, run_path, repo)
        _enrich_l2_catalogs(run_path, repo)
        return result, None
    except Exception:
        for name in STREAM_FILES:
            path = run_path / name
            if name in existing_streams:
                path.write_bytes(existing_streams[name])
            elif path.exists():
                path.unlink()
        return None, traceback.format_exc()
