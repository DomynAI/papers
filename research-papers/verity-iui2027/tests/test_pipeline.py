"""Stages 0 to 4 need no model: they must run end to end and give identical artefacts every time."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

# Files allowed to differ between two runs: the ingest timestamp and the stage logs.
VOLATILE = {"00_ingest_report.json"}


def _digests(run_dir: Path) -> dict[str, str]:
    return {
        str(path.relative_to(run_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name not in VOLATILE and not path.name.endswith("_bg_log.txt")
    }


def test_stages_0_to_4_are_deterministic(run_stages, tmp_path: Path) -> None:
    run_a, dir_a, _ = run_stages(tmp_path / "a")
    run_b, dir_b, _ = run_stages(tmp_path / "b")
    assert run_a == run_b
    digests_a = _digests(dir_a)
    assert digests_a == _digests(dir_b)
    for name in (
        "01_profiling_pack.json",
        "02_pre_existing_issues.json",
        "03_column_role_manifest.json",
        "04_rule_catalog_L0.json",
    ):
        assert name in digests_a


def test_stage_messages_and_catalogue(run_stages, tmp_path: Path) -> None:
    _, run_dir, messages = run_stages(tmp_path)
    assert messages[2] == "Column roles assigned (8 column(s))."
    catalog = json.loads((run_dir / "04_rule_catalog_L0.json").read_text())
    rules = catalog["rules"]
    assert rules
    assert all(rule.get("rule_id") for rule in rules)


def test_ingest_report_records_the_table(run_stages, tmp_path: Path) -> None:
    _, run_dir, _ = run_stages(tmp_path)
    report = json.loads((run_dir / "00_ingest_report.json").read_text())
    table = report["tables"][0]
    assert table["row_count"] == 400
    assert table["column_count"] == 8
