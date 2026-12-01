# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""CSV dialect sniffing."""

from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass
class CsvDialect:
    """CSV dialect detected from a sample of the file."""

    delimiter: str = ","
    quotechar: str = '"'
    has_header: bool = True
    line_terminator: str = "\r\n"


def sniff_csv(raw_bytes: bytes, sample_size: int = 65536) -> tuple[CsvDialect, list[str]]:
    """Sniff CSV dialect from first sample_size bytes. Returns (dialect, warnings)."""
    warnings: list[str] = []
    sample = raw_bytes[:sample_size].decode("utf-8", errors="replace")

    if "\r\n" in sample:
        line_terminator = "\r\n"
    elif "\r" in sample:
        line_terminator = "\r"
    else:
        line_terminator = "\n"

    try:
        sniffer = csv.Sniffer()
        py_dialect = sniffer.sniff(sample)
        try:
            has_header = sniffer.has_header(sample)
        except csv.Error:
            has_header = True
        return CsvDialect(
            delimiter=py_dialect.delimiter,
            quotechar=py_dialect.quotechar or '"',
            has_header=has_header,
            line_terminator=line_terminator,
        ), warnings
    except csv.Error as exc:
        warnings.append(f"CSV sniffing failed ({exc}); falling back to comma + double-quote")
        return CsvDialect(line_terminator=line_terminator), warnings
