# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""VERITY review workspace — a mixed-initiative interface for sealing DQ rules.

Drives the ``verity_builder`` pipeline and reviews the artefacts it writes under
``runs/<run_id>/``. Every stage is called through its library entry point, so
artefact bytes are identical for identical inputs.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flask import Flask

__all__ = ["create_app"]


def create_app(*args: Any, **kwargs: Any) -> "Flask":
    """Lazy re-export, so importing an adapter does not pull in Flask."""
    from verity_web.app import create_app as _create_app

    return _create_app(*args, **kwargs)
