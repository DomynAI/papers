# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Deterministic seed management for the Level-0 pipeline.

Every stage that needs randomness calls ``GlobalSeed(seed).derive("<stage_label>")``.
Reviewers can grep for .derive( to find one call per stochastic stage.
"""

from __future__ import annotations

import hashlib
import hmac
import random
import uuid
from dataclasses import dataclass

import numpy as np

# Fixed namespace for deterministic_uuid (RFC 4122 UUID URL namespace).
_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


@dataclass(frozen=True)
class GlobalSeed:
    """Run seed from which every stage derives its own sub-seed."""

    seed: int

    def derive(self, label: str) -> int:
        """Sub-seed for a named stage: HMAC-SHA256(seed_bytes, label)[:8]."""
        key = str(self.seed).encode()
        digest = hmac.new(key, label.encode(), hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big")


def deterministic_uuid(*parts: str | int) -> str:
    """uuid5 with a fixed namespace; identical inputs → identical UUID."""
    name = "|".join(str(p) for p in parts)
    return str(uuid.uuid5(_NAMESPACE, name))


def numpy_rng(seed: int) -> np.random.Generator:
    """Return a NumPy generator seeded with ``seed``."""
    return np.random.default_rng(seed)


def python_random(seed: int) -> random.Random:
    """Return a standard-library random generator seeded with ``seed``."""
    rng = random.Random()
    rng.seed(seed)
    return rng
