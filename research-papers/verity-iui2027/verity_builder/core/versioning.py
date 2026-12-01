# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Pipeline version tag, read once from pyproject.toml at import time."""

from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ImportError:  # Python < 3.11, which requires-python excludes
    import tomli as tomllib  # type: ignore[no-redef]

_PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"
_data = tomllib.loads(_PYPROJECT.read_text())

PIPELINE_VERSION: str = _data.get("tool", {}).get("verity_builder", {}).get("pipeline_version", "0.1.0")

STAGE_VERSIONS: dict[str, str] = dict.fromkeys(
    [
        "stage0",
        "stage1",
        "stage2",
        "stage3",
        "stage4",
        "stage_l2",
        "stage_human_review",
        "stage_execute",
        "stage_export",
    ],
    PIPELINE_VERSION,
)
