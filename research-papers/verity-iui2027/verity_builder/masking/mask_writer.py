# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Bitset mask writer for Stage 2 outputs.

The mask is packed 64 columns per ``int64`` lane (``mask_bitset`` when the table
has ≤64 columns, else ``mask_bitset_<chunk>``), bit ``i`` of a lane holding the
flag for the i-th column of that chunk. Packing and unpacking are vectorised in
numpy, so no table is looped over cell by cell in Python.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _chunk_count(column_count: int) -> int:
    return max(1, (column_count + 63) // 64)


def _chunk_name(chunk_idx: int, chunks: int) -> str:
    return "mask_bitset" if chunks == 1 else f"mask_bitset_{chunk_idx}"


def write_mask_parquet(path: Path, mask: np.ndarray) -> None:
    """Write a boolean cell mask to Parquet, packing 64 columns into each integer column."""
    mask = np.asarray(mask, dtype=bool)
    row_count, column_count = mask.shape
    chunks = _chunk_count(column_count)
    arrays: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(row_count, dtype=np.int64)),
    }
    for chunk_idx in range(chunks):
        start = chunk_idx * 64
        stop = min(start + 64, column_count)
        weights = np.uint64(1) << np.arange(stop - start, dtype=np.uint64)
        # (rows, width) bools → one uint64 lane per row, bit i = column start+i.
        packed = (mask[:, start:stop].astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)
        # Store as int64; the bit pattern is preserved.
        arrays[_chunk_name(chunk_idx, chunks)] = pa.array(packed.view(np.int64))

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(arrays), path)


def read_mask_parquet(path: Path, column_count: int) -> np.ndarray:
    """Read a cell mask written by ``write_mask_parquet``."""
    table = pq.read_table(path)
    row_count = table.num_rows
    chunks = _chunk_count(column_count)
    mask = np.zeros((row_count, column_count), dtype=bool)
    for chunk_idx in range(chunks):
        packed = table[_chunk_name(chunk_idx, chunks)].to_numpy().astype(np.int64).view(np.uint64)
        start = chunk_idx * 64
        stop = min(start + 64, column_count)
        shifts = np.arange(stop - start, dtype=np.uint64)
        bits = (packed[:, None] >> shifts[None, :]) & np.uint64(1)
        mask[:, start:stop] = bits.astype(bool)
    return mask
