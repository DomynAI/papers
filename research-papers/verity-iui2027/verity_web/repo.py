# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Process-wide singletons: the artefact repository and cached JSON reads."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from verity_builder.core.artifacts import ArtifactRepository
from verity_web import config


@lru_cache(maxsize=1)
def get_repo() -> ArtifactRepository:
    """The artefact registry for this process, created on first use."""
    return ArtifactRepository(db_url=config.DB_URL, root=config.RUNS_ROOT)


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON artefact, returning *default* on any failure.

    Deliberately uncached: the pipeline writes these files while the server is
    running, and a stale read would show a reviewer the wrong evidence.
    """
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default
