# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Per-family rule executors.

Each executor takes a sealed-rule dict, the resolved target ``table_id`` and a
shared :class:`ExecContext`, and returns an :class:`ExecOutcome`. The engine
turns that into a :class:`~verity_builder.execution.schemas.RuleVerdict`.
"""

from __future__ import annotations

from verity_builder.execution.executors._common import ExecContext, ExecOutcome

__all__ = ["ExecContext", "ExecOutcome"]
