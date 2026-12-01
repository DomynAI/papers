# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Paths, feature flags, and LLM settings for the review workspace."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]

# Load the project ``.env`` before any setting below is read, so a key placed in
# ``.env`` (what HOWTO.md tells people to do) reaches the app. ``override=False``
# keeps a real environment variable winning over the file. Every setting of the
# review workspace is read in this module.
_ENV_FILE = PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    try:
        from dotenv import load_dotenv

        load_dotenv(_ENV_FILE, override=False)
    except ImportError:
        pass
#: Overridable so a study session or a test can work against a copy of the runs
#: without touching the real ones.
RUNS_ROOT = Path(os.getenv("VERITY_RUNS_ROOT") or (PROJECT_ROOT / "runs"))
#: Where uploaded files and export bundles are written.
UPLOAD_DIR = Path(os.getenv("VERITY_UPLOAD_DIR") or (PROJECT_ROOT / "uploads"))
EXPORT_DIR = Path(os.getenv("VERITY_EXPORT_DIR") or (PROJECT_ROOT / "exports"))

DB_URL = os.getenv("VERITY_DB_URL", "sqlite:///verity_builder.db")

#: Stubs the formalisation LLM with recorded responses keyed on request text, so
#: the authoring loop is deterministic on a conference stage.
DEMO_MODE = os.getenv("VERITY_DEMO", "") not in ("", "0", "false")

#: Who the review log records as the actor: one reviewer per server process.
ACTOR = os.getenv("VERITY_ACTOR", "reviewer")

DEFAULT_SEED = int(os.getenv("VERITY_SEED", "42"))


def llm_settings() -> dict:
    """Oracle settings, defaulting to ``Level2Config``'s own values."""
    from verity_builder.level2.schemas import Level2Config

    defaults = Level2Config(oracle_model=os.getenv("VERITY_L2_ORACLE_MODEL", Level2Config().oracle_model))
    return {
        "endpoint": os.getenv("VERITY_LLM_BASE_URL", "http://localhost:8000/v1"),
        "model": defaults.oracle_model,
        "api_key": os.getenv("VERITY_LLM_API_KEY", ""),
        "temperature": float(defaults.temperature),
        "max_workers": int(os.getenv("VERITY_L2_MAX_WORKERS", "8")),
    }
