# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Background task runner for long-running stage computations.

Each stage submits its blocking work here so a page navigation does not kill
in-progress computation. Tasks run in daemon threads; status is written to
hidden JSON files inside the run directory so any request can poll them.

Usage::

    from verity_web import bg_task as _bg

    # submit (fn returns str|None as done-message, or raises on error):
    _bg.submit(run_dir, "stage4", fn)

    # poll:
    task = _bg.get(run_dir, "stage4")
    # task["status"] in {"idle", "running", "done", "error"}
    # task.get("msg")    — success message when done
    # task.get("error")  — error string when error

    # clear before re-run:
    _bg.clear(run_dir, "stage4")

    # streaming log (stages with progress callbacks):
    _bg.log_write(run_dir, "stage4", "Step 1 done")
    lines = _bg.log_read(run_dir, "stage4", last_n=20)
"""

from __future__ import annotations

import json
import threading
import traceback
from collections.abc import Callable
from pathlib import Path

_active: dict[str, threading.Thread] = {}
_lock = threading.Lock()


def _sp(run_dir: Path, key: str) -> Path:
    return run_dir / f".{key}_bg.json"


def _lp(run_dir: Path, key: str) -> Path:
    return run_dir / f".{key}_bg_log.txt"


def submit(run_dir: Path, stage_key: str, fn: Callable[[], str | None]) -> None:
    """Spawn *fn* in a daemon thread; write outcome to ``.<stage_key>_bg.json``.

    *fn* should return a human-readable done-message string, or ``None``.
    Any exception raised by *fn* is caught and stored as ``{"status": "error"}``.
    """
    k = f"{run_dir}|{stage_key}"
    sp = _sp(run_dir, stage_key)
    with _lock:
        if k in _active and _active[k].is_alive():
            return
        sp.write_text(json.dumps({"status": "running"}))

    def _run() -> None:
        try:
            msg = fn()
            data: dict = {"status": "done"}
            if msg:
                data["msg"] = str(msg)
            sp.write_text(json.dumps(data))
        except Exception as exc:
            sp.write_text(
                json.dumps(
                    {
                        "status": "error",
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            )
        finally:
            with _lock:
                _active.pop(k, None)

    t = threading.Thread(target=_run, daemon=True, name=f"verity-{stage_key}")
    with _lock:
        _active[k] = t
    t.start()


def get(run_dir: Path, stage_key: str) -> dict:
    """Return the task status dict for *stage_key*.

    Possible ``status`` values: ``"idle"``, ``"running"``, ``"done"``,
    ``"error"``.
    """
    sp = _sp(run_dir, stage_key)
    if not sp.exists():
        return {"status": "idle"}
    try:
        d = json.loads(sp.read_text())
    except Exception:
        return {"status": "idle"}
    if d.get("status") == "running":
        k = f"{run_dir}|{stage_key}"
        with _lock:
            alive = k in _active and _active[k].is_alive()
        if not alive:
            d = {"status": "error", "error": "Task ended unexpectedly."}
            try:
                sp.write_text(json.dumps(d))
            except Exception:
                pass
    return d


def is_running(run_dir: Path, stage_key: str) -> bool:
    """Whether the stage's background task is marked as running."""
    return get(run_dir, stage_key).get("status") == "running"


def clear(run_dir: Path, stage_key: str) -> None:
    """Remove status and log files so the task can be re-submitted."""
    for p in (_sp(run_dir, stage_key), _lp(run_dir, stage_key)):
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


def log_write(run_dir: Path, stage_key: str, message: str) -> None:
    """Append *message* as a plain-text line to the stage's log file (thread-safe)."""
    try:
        with Path(_lp(run_dir, stage_key)).open("a") as f:
            f.write(message + "\n")
    except Exception:
        pass


def log_read(run_dir: Path, stage_key: str, last_n: int = 30) -> list[str]:
    """Return the last *last_n* plain-text lines from the stage's log file."""
    p = _lp(run_dir, stage_key)
    if not p.exists():
        return []
    try:
        lines = p.read_text().splitlines()
        return lines[-last_n:]
    except Exception:
        return []


def log_write_json(run_dir: Path, stage_key: str, data: dict) -> None:
    """Append *data* as a JSON line to the stage's log file (thread-safe)."""
    try:
        with Path(_lp(run_dir, stage_key)).open("a") as f:
            f.write(json.dumps(data) + "\n")
    except Exception:
        pass


def log_read_json(run_dir: Path, stage_key: str, last_n: int = 500) -> list[dict]:
    """Return up to *last_n* parsed JSON objects from the stage's log file."""
    p = _lp(run_dir, stage_key)
    if not p.exists():
        return []
    try:
        results: list[dict] = []
        for line in p.read_text().splitlines()[-last_n:]:
            try:
                results.append(json.loads(line))
            except Exception:
                pass
        return results
    except Exception:
        return []
