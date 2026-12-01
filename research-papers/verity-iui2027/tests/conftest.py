"""Shared fixtures: a synthetic orders table and a helper that runs stages 0 to 4 on it."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SEED = 42


def orders_csv() -> bytes:
    """A 400-row orders table with keys, a date, a derived total and a constant column."""
    rng = np.random.default_rng(7)
    n = 400
    df = pd.DataFrame(
        {
            "order_id": np.arange(1, n + 1),
            "customer_id": rng.integers(1, 60, n),
            "country": rng.choice(["IT", "FR", "DE", "ES"], n),
            "order_date": pd.date_range("2025-01-01", periods=n, freq="6h").strftime("%Y-%m-%d"),
            "quantity": rng.integers(1, 10, n),
            "unit_price": rng.uniform(5, 100, n).round(2),
        }
    )
    df["total"] = (df["quantity"] * df["unit_price"]).round(2)
    df["currency"] = "EUR"
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


@pytest.fixture
def run_stages(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], tuple[str, Path, list[str]]]:
    """Return a function that ingests the orders table and runs stages 1 to 4 under ``root``."""
    from verity_web import config, pipeline, repo, runs

    def run(root: Path) -> tuple[str, Path, list[str]]:
        root.mkdir(parents=True, exist_ok=True)
        # Desbordante writes myeasylog.log into the working directory.
        monkeypatch.chdir(root)
        # get_repo keeps one registry per process; each run here needs its own.
        repo.get_repo.cache_clear()
        monkeypatch.setattr(config, "RUNS_ROOT", root / "runs")
        monkeypatch.setattr(config, "UPLOAD_DIR", root / "uploads")
        monkeypatch.setattr(config, "DB_URL", f"sqlite:///{root / 'registry.db'}")
        run_id = runs.ingest(orders_csv(), "orders.csv", seed=SEED)
        run_dir = runs.run_dir(run_id)
        messages = [
            stage(run_id, run_dir, SEED)
            for stage in (pipeline._stage1, pipeline._stage2, pipeline._stage3, pipeline._stage4)
        ]
        return run_id, run_dir, messages

    return run
