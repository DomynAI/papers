# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Package a pipeline run as a self-contained ``.zip`` instance bundle.

The bundle holds every artefact a downstream consumer (evaluation, audit,
reproduction) needs, under stable names so an external harness reads it unchanged.

The bundle contains:
  - every pipeline artefact present on disk (ingest report, profiling pack,
    pre-existing issues, role manifest, L0/L2 catalogs, conjectured catalog,
    context bundles, per-bundle TaB-CoT reasoning, streams, human review, sealed
    pack, cross-run review memory, violation report);
  - the source/mask parquet tables;
  - derived convenience files: ``rules.csv`` and ``rules.sql``;
  - generated ``pipeline_metadata.json``, ``checksums.txt`` and ``README.md``.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from verity_builder.core.versioning import PIPELINE_VERSION
from verity_builder.execution.engine import classify_predicate
from verity_builder.execution.schemas import ARTEFACT_VIOLATION_REPORT

# Map each run-dir artefact to its archive name without the ``NN_`` ordering prefix,
# so the archive reads as a flat, self-describing instance. The violation report is
# written from the in-memory doc, so it is not listed here.
_BUNDLE_FILES: dict[str, str] = {
    "00_ingest_report.json": "ingest_report.json",
    "01_profiling_pack.json": "profiling_pack.json",
    "02_pre_existing_issues.json": "pre_existing_issues.json",
    "03_column_role_manifest.json": "column_role_manifest.json",
    "04_rule_catalog_L0.json": "rule_catalog_L0.json",
    "06_stream1.json": "stream1.json",
    "06_stream2.json": "stream2.json",
    "06_stream3.json": "stream3.json",
    "07_l2_context_bundles.json": "l2_context_bundles.json",
    "07_rule_catalog_L2.json": "rule_catalog_L2.json",
    "07_rule_catalog_L2_conjectured.json": "rule_catalog_L2_conjectured.json",
    "07_l2_meta.json": "l2_meta.json",
    "07_l2_human_review.json": "l2_human_review.json",
    "07_l2_sealed_rule_pack.json": "l2_sealed_rule_pack.json",
    "l2_review_memory.json": "l2_review_memory.json",
}

# Directories copied wholesale (parquet tables + per-bundle reasoning).
_BUNDLE_DIRS: dict[str, str] = {
    "00_tables": "tables",
    "02_masks": "masks",
    "07_l2_tab_cot": "l2_tab_cot",
}

# Source names already emitted from in-memory docs — skip if also on disk.
_HANDLED_IN_MEMORY = frozenset({"07_l2_sealed_rule_pack.json", ARTEFACT_VIOLATION_REPORT})

_CSV_COLUMNS = ["rule_id", "table", "columns", "rule_type", "formal_predicate", "natural_language", "source"]


def _read_json(path: Path, *, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _is_internal_artefact(name: str) -> bool:
    """Return True for run-directory entries that do not belong in the exported bundle.

    These are transient sidecars (hidden ``.stageN_bg*``), the registry's binary
    seals (``*.bin``) and their ``stageN_*`` JSON mirrors.
    """
    return name.startswith(".") or name.startswith("stage") or name.endswith(".bin")


def _rules_dataframe(rules: list[dict]) -> pd.DataFrame:
    rows = []
    for r in rules:
        rows.append(
            {
                "rule_id": r.get("rule_id", ""),
                "table": r.get("table", ""),
                "columns": ", ".join(r.get("columns") or []),
                "rule_type": r.get("rule_type", ""),
                "formal_predicate": r.get("formal_predicate", ""),
                "natural_language": r.get("natural_language", ""),
                "source": r.get("source", ""),
            }
        )
    return pd.DataFrame(rows, columns=_CSV_COLUMNS)


def _rules_to_sql(rules: list[dict]) -> str:
    """Emit a `WHERE NOT (predicate)` assertion per row-level rule.

    Non row-level rules (FD, referential, aggregates, temporal macros) have no
    portable single-table SQL form, so they are emitted as commented stubs.
    """
    lines = ["-- Data quality rules exported by VERITY.", "-- Each query returns the rows that VIOLATE the rule.\n"]
    for r in rules:
        pred = (r.get("formal_predicate") or "").strip()
        table = r.get("table") or "<table>"
        rid = r.get("rule_id", "")
        nl = (r.get("natural_language") or "").replace("\n", " ")
        lines.append(f"-- [{rid}] {nl}")
        if pred and classify_predicate(pred) == "sql_row":
            lines.append(f"SELECT * FROM {table} WHERE NOT ({pred});\n")
        else:
            kind = classify_predicate(pred) if pred else "documentation-only"
            lines.append(f"--   (not a row-level SQL rule: {kind}) predicate: {pred}\n")
    return "\n".join(lines)


def _pipeline_metadata(run_dir: Path, sealed_doc: dict, report_doc: dict | None) -> dict:
    """Synthesise ``pipeline_metadata.json`` from whatever artefacts are present."""
    meta = _read_json(run_dir / "07_l2_meta.json", default={}) or {}
    ingest = _read_json(run_dir / "00_ingest_report.json", default={}) or {}
    md = {
        "run_id": run_dir.name,
        "pipeline_version": meta.get("pipeline_version") or sealed_doc.get("pipeline_version") or PIPELINE_VERSION,
        "seed": meta.get("seed"),
        "snapshot_id": ingest.get("snapshot_id"),
        "dataset_name": ingest.get("dataset_name") or ingest.get("dataset"),
        "n_rules": len(sealed_doc.get("rules") or []),
        "counts_by_source": sealed_doc.get("counts_by_source") or {},
        "sealed": bool(sealed_doc.get("sealed")),
        "has_violation_report": report_doc is not None,
    }
    if report_doc:
        md["execution"] = {
            "counts_by_status": report_doc.get("counts_by_status") or {},
            "total_violations": report_doc.get("total_violations", 0),
        }
    return md


def _readme(run_dir: Path, sealed_doc: dict, report_doc: dict | None, members: dict[str, bytes] | None = None) -> str:
    n = len(sealed_doc.get("rules") or [])
    lines = [
        "# VERITY Rule-Pipeline Instance",
        "",
        f"- Run: `{run_dir.name}`",
        f"- Pipeline version: `{PIPELINE_VERSION}`",
        f"- Rules (sealed): **{n}**",
    ]
    if report_doc:
        sc = report_doc.get("counts_by_status") or {}
        lines.append(
            f"- Last execution: {sc.get('PASS', 0)} passed, {sc.get('FAIL', 0)} failed, "
            f"{report_doc.get('total_violations', 0)} total violations."
        )
    lines += [
        "",
        "## Key artefacts",
        "- `profiling_pack.json` — full schema/distribution/relationship profile.",
        "- `pre_existing_issues.json` — data-health findings from masking.",
        "- `column_role_manifest.json` — inferred column roles.",
        "- `rule_catalog_L0.json` / `rule_catalog_L2.json` — mined + contextual rule catalogs.",
        "- `rule_catalog_L2_conjectured.json` — low-confidence conjectured rules (archived separately).",
        "- `l2_context_bundles.json`, `l2_tab_cot/` — the TaB-CoT reasoning inputs and per-bundle runs.",
        "- `l2_meta.json` — engine provenance (timings, agreement, runs-per-bundle).",
        "- `l2_human_review.json`, `l2_sealed_rule_pack.json` — review list and the approved pack.",
        "- `l2_review_memory.json` — cross-run review verdicts.",
        "- `stream1.json` / `stream2.json` / `stream3.json` — evaluation streams.",
        "- `violation_report.json` — per-rule pass/fail + sample violations (if Rule Execution ran).",
        "- `tables/`, `masks/` — source and mask parquet tables.",
        "- `rules.csv`, `rules.sql` — convenience exports of the sealed rules.",
        "- `pipeline_metadata.json`, `checksums.txt` — run metadata and integrity manifest.",
    ]
    if members:
        lines += [
            "",
            f"## Manifest ({len(members) + 1} files)",  # +1 for checksums.txt added later
            *(f"- `{name}`" for name in sorted(members)),
        ]
    return "\n".join(lines)


def _collect_bundle_members(run_dir: Path, sealed_doc: dict, report_doc: dict | None) -> dict[str, bytes]:
    """Gather every member of the instance bundle as ``{archive_name: bytes}``.

    Order: in-memory derived files, manifest-renamed artefacts, copied directories,
    then a catch-all sweep so any artefact not in the manifest (e.g. a future one)
    is still shipped under its own name. ``checksums.txt`` is added by the caller
    last so it can hash everything here.
    """
    rules = sealed_doc.get("rules") or []
    members: dict[str, bytes] = {}

    def _add(name: str, data: str | bytes) -> None:
        members[name] = data.encode("utf-8") if isinstance(data, str) else data

    _add("l2_sealed_rule_pack.json", json.dumps(sealed_doc, indent=2, ensure_ascii=False))
    _add("rules.csv", _rules_dataframe(rules).to_csv(index=False))
    _add("rules.sql", _rules_to_sql(rules))
    if report_doc:
        _add("violation_report.json", json.dumps(report_doc, indent=2, ensure_ascii=False))

    for src_name, archive_name in _BUNDLE_FILES.items():
        src = run_dir / src_name
        if src.is_file():
            _add(archive_name, src.read_bytes())

    for src_dir, archive_dir in _BUNDLE_DIRS.items():
        d = run_dir / src_dir
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file():
                _add(f"{archive_dir}/{f.relative_to(d).as_posix()}", f.read_bytes())

    mapped_dirs = set(_BUNDLE_DIRS)
    for entry in sorted(run_dir.iterdir()):
        if _is_internal_artefact(entry.name):
            continue
        if entry.name in _BUNDLE_FILES or entry.name in _HANDLED_IN_MEMORY:
            continue
        if entry.is_file():
            _add(entry.name, entry.read_bytes())
        elif entry.is_dir() and entry.name not in mapped_dirs:
            for f in sorted(entry.rglob("*")):
                if f.is_file():
                    _add(f"{entry.name}/{f.relative_to(entry).as_posix()}", f.read_bytes())

    _add(
        "pipeline_metadata.json",
        json.dumps(_pipeline_metadata(run_dir, sealed_doc, report_doc), indent=2, ensure_ascii=False),
    )
    _add("README.md", _readme(run_dir, sealed_doc, report_doc, members))
    return members


def _checksums(members: dict[str, bytes]) -> str:
    """SHA-256 of every member, sorted by name — a manifest for integrity checks."""
    lines = [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in sorted(members.items())]
    return "\n".join(lines) + "\n"


def build_zip(run_dir: Path, sealed_doc: dict, report_doc: dict | None) -> bytes:
    """Return the instance bundle for *run_dir* as in-memory zip bytes."""
    members = _collect_bundle_members(run_dir, sealed_doc, report_doc)
    members["checksums.txt"] = _checksums(members).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in sorted(members.items()):
            zf.writestr(name, data)
    return buf.getvalue()
