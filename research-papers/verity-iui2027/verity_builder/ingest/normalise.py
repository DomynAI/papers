# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Column-name normalisation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class NormaliseResult:
    """Normalised column names and the original names that collided."""

    column_names: list[str]
    collisions: list[str] = field(default_factory=list)


def normalise_columns(raw_names: list[str]) -> NormaliseResult:
    """Normalise column names.

    Strips whitespace, replaces inner whitespace with ``_``, lowercases when
    needed and deduplicates with ``_2``/``_3`` suffixes.
    """
    stepped: list[str] = []
    for name in raw_names:
        n = name.strip()
        n = re.sub(r"\s+", "_", n)
        if n.isupper() or _mixed_case_majority(n):
            n = n.lower()
        stepped.append(n)

    if len(stepped) > 1000:
        return _deduplicate_wide(stepped)
    return _deduplicate(stepped)


def _mixed_case_majority(s: str) -> bool:
    alpha = [c for c in s if c.isalpha()]
    if not alpha:
        return False
    return sum(1 for c in alpha if c.isupper()) > len(alpha) / 2


def _deduplicate(names: list[str]) -> NormaliseResult:
    seen: dict[str, int] = {}
    result: list[str] = []
    collisions: list[str] = []

    for name in names:
        if name not in seen:
            seen[name] = 1
            result.append(name)
        else:
            seen[name] += 1
            new_name = f"{name}_{seen[name]}"
            result.append(new_name)
            if name not in collisions:
                collisions.append(name)

    return NormaliseResult(column_names=result, collisions=collisions)


def _deduplicate_wide(names: list[str]) -> NormaliseResult:
    """O(n) deduplication for tables with >1000 columns."""
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    collisions = [n for n, c in counts.items() if c > 1]

    seen: dict[str, int] = {}
    result: list[str] = []
    for name in names:
        if name not in seen:
            seen[name] = 1
            result.append(name)
        else:
            seen[name] += 1
            result.append(f"{name}_{seen[name]}")

    return NormaliseResult(column_names=result, collisions=collisions)
