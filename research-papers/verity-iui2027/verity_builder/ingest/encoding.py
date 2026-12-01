# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Encoding detection and UTF-8 normalisation using chardet."""

from __future__ import annotations

from dataclasses import dataclass, field

import chardet


@dataclass
class EncodingResult:
    """Detected text encoding and the file's bytes re-encoded as UTF-8."""

    detected: str
    normalised_to: str = "utf-8"
    lossy: bool = False
    utf8_bytes: bytes = field(default_factory=bytes)


_UTF8_ALIASES = frozenset({"utf-8", "utf8", "ascii", "utf-8-sig"})


def detect_and_normalise(raw: bytes) -> EncodingResult:
    """Detect encoding from first 1 MB; re-encode to UTF-8 if needed."""
    sample = raw[:1_000_000]
    detection = chardet.detect(sample)
    detected = (detection.get("encoding") or "utf-8").strip()

    if detected.lower().replace("-", "").replace("_", "") in {
        a.replace("-", "").replace("_", "") for a in _UTF8_ALIASES
    }:
        return EncodingResult(
            detected=detected,
            normalised_to="utf-8",
            lossy=False,
            utf8_bytes=raw,
        )

    try:
        text = raw.decode(detected, errors="replace")
    except (LookupError, UnicodeDecodeError):
        text = raw.decode("utf-8", errors="replace")
        detected = "utf-8"

    lossy = "�" in text
    return EncodingResult(
        detected=detected,
        normalised_to="utf-8",
        lossy=lossy,
        utf8_bytes=text.encode("utf-8"),
    )
