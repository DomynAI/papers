"""The review workspace starts, lists runs and renders the pipeline screens of a run without a model."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from verity_web.app import create_app


def test_signing_key_differs_per_app() -> None:
    assert create_app().secret_key != create_app().secret_key


def test_screens_of_a_fresh_run(run_stages, tmp_path: Path) -> None:
    run_id, _, _ = run_stages(tmp_path)
    client = create_app().test_client()
    home = client.get("/")
    assert home.status_code == 200
    assert run_id[:8].encode() in home.data
    for page in ("pipeline", "symbolic", "columns"):
        assert client.get(f"/run/{run_id}/{page}").status_code == 200, page


def test_folders_follow_the_environment(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "VERITY_RUNS_ROOT": str(tmp_path / "r"),
        "VERITY_UPLOAD_DIR": str(tmp_path / "u"),
        "VERITY_EXPORT_DIR": str(tmp_path / "e"),
    }
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from verity_web import config; print(config.RUNS_ROOT, config.UPLOAD_DIR, config.EXPORT_DIR)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == [str(tmp_path / "r"), str(tmp_path / "u"), str(tmp_path / "e")]
