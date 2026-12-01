# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Discover multi-column dependencies for the Stage 1.4 relationship sub-tree (Level 1).

Find exact FD, AFD, PFD and DC dependencies with Desbordante (AFD has a pure-Python
fallback), and derive CFDs from the AFDs in process. Merge the exact FDs and AFDs into
`functional_dependencies`, and add the other families beside the Level 0 keys of the
`relationships` sub-tree.
`relationship.py` calls `discover_level1_safe`, which runs `discover_level1` in
a subprocess. Each dependency family has its own module.
"""

from __future__ import annotations

import multiprocessing
import os
import pathlib
import time
from collections.abc import Callable
from typing import Any, Optional

from verity_builder.core.determinism import GlobalSeed

from .afd import discover_afds
from .cfd import discover_cfds
from .dc import discover_dcs
from .engine import DesbordanteSession, available_families, desbordante_version
from .fd import discover_exact_fds
from .filters import apply_filters
from .pfd import discover_pfds
from .router import ColumnInfo, ColumnTypeRouter
from .schemas import ALL_FAMILIES, Level1Config, Level1Rule

__all__ = [
    "ColumnInfo",
    "ColumnTypeRouter",
    "Level1Config",
    "Level1Rule",
    "discover_level1",
    "discover_level1_safe",
]

# Level 0 relationship keys, for reference: nothing reads this tuple, and it omits
# `inclusion_dependencies`. Level 1 enriches only `functional_dependencies` and adds
# three arrays and the meta block beside them.
_EXISTING_KEYS = (
    "functional_dependencies",
    "candidate_foreign_keys",
    "numeric_associations",
    "categorical_associations",
    "linear_combinations",
    "ordering_pairs",
)


def _fd_key(lhs: list[str], rhs: str | None) -> tuple:
    """Dedup key shared by TANE-lite and Level 1 FDs."""
    return (tuple(sorted(lhs)), rhs)


# Copy these provenance flags onto FD dicts by hand. PFD/DC/CFD rules serialise
# them through ``to_json_dict()``, but FD/AFD rules are re-encoded by
# ``_new_fd_dict`` and ``_merge_fd_family``; without the copy, the constant-RHS,
# minimal-cover and reciprocal-mirror suppressions never reach Level 2, where
# signals.py reads them off the FD dict. Keep this list in sync with Level1Rule.
_FD_PROVENANCE_FIELDS = (
    "trivial_reason",
    "suppressed",
    "subsumed_by",
    "reciprocal_of",
    "bijection_note",
)


def _fd_provenance(rule: Level1Rule) -> dict:
    """Extract the provenance flags from a Level 1 rule."""
    return {field: getattr(rule, field) for field in _FD_PROVENANCE_FIELDS}


def _new_fd_dict(rule: Level1Rule) -> dict:
    """Build a merged FD dict from a Level 1 rule.

    The dict carries the six standard FD fields plus the optional Level 1 provenance fields.
    """
    from .fd import _tag_for

    return {
        "lhs": list(rule.lhs),
        "rhs": rule.rhs,
        "support_rate": rule.support_rate,
        "n_groups": rule.n_groups,
        "conflicting_groups": rule.conflicting_groups,
        "tag": _tag_for(rule.support_rate),
        "family": rule.family,
        "algorithm": rule.algorithm,
        "metric": rule.metric,
        "metric_value": rule.metric_value,
        "sources": [rule.algorithm],
        "predicate_repr": rule.predicate_repr,
        "nl_description": rule.nl_description,
        **_fd_provenance(rule),
    }


def _merge_fd_family(
    existing_fds: list[dict],
    exact_rules: list[Level1Rule],
    afd_rules: list[Level1Rule],
) -> list[dict]:
    """Merge exact FDs and AFDs into the TANE-lite array.

    Records are keyed by ``(sorted(lhs), rhs)``. Existing records keep the six
    fields the UI table reads and gain optional Level 1 fields. Priority:

    * Exact FDs apply first. On a shared key they take the max support and the
      Level 1 provenance, and keep the existing tag.
    * An AFD on a shared key unions its algorithm into `sources` and takes over
      the provenance of any record that is not an exact FD, so it never
      downgrades an exact FD.
    """
    by_key: dict[tuple, dict] = {}
    for fd in existing_fds:
        d = dict(fd)
        sources = list(d.get("sources", []))
        if "tane_lite" not in sources:
            sources.append("tane_lite")
        d["sources"] = sources
        by_key[_fd_key(d["lhs"], d.get("rhs"))] = d

    # Exact FDs first (authoritative).
    for rule in exact_rules:
        key = _fd_key(rule.lhs, rule.rhs)
        d = by_key.get(key)
        if d is not None:
            d["support_rate"] = max(float(d.get("support_rate", 0.0)), rule.support_rate)
            d["family"] = "FD"
            d["algorithm"] = rule.algorithm
            d["metric"] = rule.metric
            # Carry the dual representation onto the merged record.
            d["predicate_repr"] = rule.predicate_repr
            d["nl_description"] = rule.nl_description
            d.update(_fd_provenance(rule))
            if rule.algorithm not in d["sources"]:
                d["sources"].append(rule.algorithm)
        else:
            by_key[key] = _new_fd_dict(rule)

    # AFDs: fill gaps, union sources on collision, never downgrade an exact FD.
    for rule in afd_rules:
        key = _fd_key(rule.lhs, rule.rhs)
        d = by_key.get(key)
        if d is not None:
            if rule.algorithm not in d["sources"]:
                d["sources"].append(rule.algorithm)
            # Promote a plain TANE-lite collision to AFD provenance (so it is
            # tagged and carries the dual representation); leave exact FDs alone.
            if d.get("metric") != "exact":
                d["family"] = "AFD"
                d["algorithm"] = rule.algorithm
                d["metric"] = rule.metric
                d["metric_value"] = rule.metric_value
                d["predicate_repr"] = rule.predicate_repr
                d["nl_description"] = rule.nl_description
                d.update(_fd_provenance(rule))
        else:
            by_key[key] = _new_fd_dict(rule)

    return sorted(
        by_key.values(),
        key=lambda d: (len(d["lhs"]), sorted(d["lhs"]), d.get("rhs") or ""),
    )


def discover_level1(
    arrow_table: Any,
    structural: dict,
    table_id: str,
    *,
    seed: int,
    version: str,
    config: Level1Config | None = None,
    role_manifest_table: dict | None = None,
    existing_relationships: dict | None = None,
    rule_catalog_l0: dict | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run enabled Level 1 families and return the augmentation block.

    Returns a dict whose keys are merged into ``relationships``::

        {
          "functional_dependencies": [...],     # existing FDs + FD/AFD rules, deduped
          "probabilistic_dependencies": [...],
          "denial_constraints": [...],
          "conditional_dependencies": [...],
          "level1_meta": {...},                  # provenance, timings, skips
        }
    """
    cfg = config or Level1Config()
    existing = existing_relationships or {}

    # Derive the Level 1 seed once; per-family sub-seeds derive from this.
    level1_seed = GlobalSeed(seed).derive("level1")

    t0 = time.perf_counter()

    # Materialise the table once with alphabetical columns so Desbordante column
    # indices map deterministically (engine.column_names) and match the router.
    df = arrow_table.to_pandas()
    df = df[sorted(df.columns)]
    session = DesbordanteSession(df, seed=level1_seed, threads=cfg.threads)
    router = ColumnTypeRouter(structural, role_manifest_table=role_manifest_table)

    avail = available_families()
    requested = set(cfg.enabled_families) & set(ALL_FAMILIES)
    families_run: list[str] = []
    families_skipped: list[dict[str, str]] = []
    timings_s: dict[str, float] = {}
    counts_pre_filter: dict[str, int] = {}
    counts_post_filter: dict[str, int] = {}
    notes: list[str] = []

    fd_rules: list[Level1Rule] = []
    afd_rules: list[Level1Rule] = []
    pfd_rules: list[Level1Rule] = []
    dc_rules: list[Level1Rule] = []
    cfd_rules: list[Level1Rule] = []
    afd_meta: dict[str, Any] = {}
    pfd_meta: dict[str, Any] = {}
    dc_meta: dict[str, Any] = {}
    cfd_meta: dict[str, Any] = {}

    # AFD has a pure-python TALE-Opt fallback and CFD is derived from the AFD
    # set in-process, so neither hard-skips on a missing native algorithm;
    # FD/PFD/DC require their native algorithm to be present.
    _has_fallback = {"AFD", "CFD"}

    # Dependency order, not alphabetical: AFD before PFD (symmetric difference);
    # FD/AFD before DC (FD-equivalence drop reads the FD key set).
    _FAMILY_ORDER = ["FD", "AFD", "PFD", "DC", "CFD"]

    for family in _FAMILY_ORDER:
        if family not in requested:
            families_skipped.append({"name": family, "reason": "disabled_in_config"})
            continue
        if not avail.get(family, False) and family not in _has_fallback:
            families_skipped.append({"name": family, "reason": "algorithm_unavailable_in_build"})
            continue
        # Soft time-budget guard: if the cumulative wall-clock already exceeds
        # the budget, skip the remaining families with a partial-coverage note
        # rather than hanging Stage 1.4. A single runaway family is separately
        # bounded by the per-family wide-table guards.
        if (time.perf_counter() - t0) > cfg.time_budget_s:
            families_skipped.append({"name": family, "reason": "time_budget_exceeded"})
            continue

        families_run.append(family)
        t_family = time.perf_counter()
        pre = post = 0

        if progress_cb is not None:
            elapsed = time.perf_counter() - t0
            budget_note = f", budget {cfg.time_budget_s - elapsed:.0f}s remaining" if cfg.time_budget_s > 0 else ""
            _algo_name = {"FD": "HyFD", "AFD": "Pyro", "PFD": "PFDTane", "DC": "FastADC", "CFD": "AFD-derived"}.get(
                family, family
            )
            progress_cb(f"{family} ({_algo_name}){budget_note}…")

        if family == "FD":
            fd_seed = GlobalSeed(level1_seed).derive("fd")
            fd_rules, fd_stats = discover_exact_fds(session, router, structural, cfg, fd_seed, version)
            pre = fd_stats["found"]
            post = fd_stats["emitted"]
            if fd_stats.get("note"):
                notes.append(fd_stats["note"])

        elif family == "AFD":
            pyro_seed = GlobalSeed(level1_seed).derive("pyro")
            _budget_remaining = max(1, int(cfg.time_budget_s - (time.perf_counter() - t0)))
            afd_rules, afd_meta = discover_afds(
                session,
                router,
                structural,
                cfg,
                pyro_seed,
                version,
                pyro_available=avail.get("AFD", False),
                time_limit_s=_budget_remaining,
            )
            pre = afd_meta["n_union"]
            post = len(afd_rules)
            if afd_meta.get("note"):
                notes.append(afd_meta["note"])

        elif family == "PFD":
            # Runs after AFD in _FAMILY_ORDER so the symmetric difference has the
            # AFD set. PerValue PFDs that AFD already found are dropped.
            pfd_seed = GlobalSeed(level1_seed).derive("pfd")
            pfd_rules, pfd_meta = discover_pfds(
                session,
                router,
                structural,
                afd_rules,
                cfg,
                pfd_seed,
                version,
                pfd_available=avail.get("PFD", False),
            )
            pre = pfd_meta["pfd_raw"]
            post = len(pfd_rules)
            if pfd_meta.get("note"):
                notes.append(pfd_meta["note"])

        elif family == "DC":
            # Runs after FD/AFD so the FD-equivalence drop has the FD key set
            # (existing TANE-lite + exact FDs + AFDs).
            dc_seed = GlobalSeed(level1_seed).derive("dc")
            fd_keys = {(tuple(sorted(fd["lhs"])), fd["rhs"]) for fd in existing.get("functional_dependencies", [])}
            fd_keys |= {(tuple(r.lhs), r.rhs) for r in fd_rules + afd_rules}
            dc_rules, dc_meta = discover_dcs(
                session,
                router,
                structural,
                cfg,
                dc_seed,
                version,
                fd_keys=fd_keys,
                dc_available=avail.get("DC", False),
            )
            pre = dc_meta["dc_raw"]
            post = len(dc_rules)
            if dc_meta.get("note"):
                notes.append(dc_meta["note"])

        elif family == "CFD":
            # Derived from the AFD set, which _FAMILY_ORDER computes first; pure
            # post-processing, no Desbordante algorithm.
            cfd_seed = GlobalSeed(level1_seed).derive("cfd")
            cfd_rules, cfd_meta = discover_cfds(session.raw_frame, router, afd_rules, cfg, cfd_seed, version)
            pre = cfd_meta["candidate_afds"]
            post = len(cfd_rules)
            if cfd_meta.get("truncated"):
                notes.append("CFD slice-test budget exhausted; coverage truncated.")

        timings_s[family] = round(time.perf_counter() - t_family, 6)
        counts_pre_filter[family] = pre
        counts_post_filter[family] = post

        if progress_cb is not None:
            progress_cb(f"  {family} done — {pre} candidates in {timings_s[family]:.1f}s")

    session.cleanup()

    # Run the five-filter pipeline over the union of all family rules,
    # filling the dual (predicate + NL) representation on survivors.
    all_rules = fd_rules + afd_rules + pfd_rules + dc_rules + cfd_rules
    if progress_cb is not None and all_rules:
        progress_cb(f"  Filtering {len(all_rules)} total candidates…")
    survivors, filter_stats = apply_filters(
        all_rules, session.raw_frame, router, rule_catalog_l0, cfg, structural=structural
    )

    # Split survivors back by family for the relationship sub-tree.
    fd_surv = [r for r in survivors if r.family == "FD"]
    afd_surv = [r for r in survivors if r.family == "AFD"]
    pfd_surv = [r for r in survivors if r.family == "PFD"]
    dc_surv = [r for r in survivors if r.family == "DC"]
    cfd_surv = [r for r in survivors if r.family == "CFD"]

    merged_fds = _merge_fd_family(existing.get("functional_dependencies", []), fd_surv, afd_surv)

    # Keep wall-clock timings out of level1_meta: they are non-deterministic and
    # would break byte-stable relationships and a stable seal.
    timings_s["total"] = round(time.perf_counter() - t0, 6)

    level1_meta = {
        "version": version,
        "seed": int(seed),
        "level1_seed": int(level1_seed),
        "desbordante_version": desbordante_version(),
        "families_run": families_run,
        "families_skipped": families_skipped,
        "config": cfg.as_dict(),
        "ran_on": "raw",  # the masked refinement in relationship.py overwrites this with "masked"
        "counts_pre_filter": counts_pre_filter,
        "counts_post_filter": counts_post_filter,
        "notes": notes,
        # Pyro-vs-TALE-Opt reproducibility counts.
        "afd": afd_meta,
        # PFD raw / ∩AFD / -AFD counts.
        "pfd": pfd_meta,
        # DC raw vs post-filter counts.
        "dc": dc_meta,
        # CFD candidate / slice-test / emit / suppress counts.
        "cfd": cfd_meta,
        # Five-filter pipeline drop counts.
        "filters": filter_stats,
    }

    augmentation: dict[str, Any] = {
        "functional_dependencies": merged_fds,
        "probabilistic_dependencies": [r.to_json_dict() for r in pfd_surv],
        "denial_constraints": [r.to_json_dict() for r in dc_surv],
        "conditional_dependencies": [r.to_json_dict() for r in cfd_surv],
        "level1_meta": level1_meta,
    }
    return augmentation


def _discover_level1_worker(
    arrow_ipc_bytes: bytes,
    structural: dict,
    table_id: str,
    seed: int,
    version: str,
    config: Level1Config,
    role_manifest_table: dict | None,
    existing_relationships: dict,
    rule_catalog_l0: dict | None,
    result_path: str,
    progress_queue: Any,
) -> None:
    """Runs in a subprocess; writes pickled (status, payload) to result_path."""
    import pickle

    import pyarrow as pa
    import pyarrow.ipc as pa_ipc

    def _progress(msg: str) -> None:
        try:
            progress_queue.put_nowait(msg)
        except Exception:
            pass

    try:
        buf = pa.py_buffer(arrow_ipc_bytes)
        reader = pa_ipc.open_stream(buf)
        arrow_table = reader.read_all()

        result = discover_level1(
            arrow_table,
            structural,
            table_id,
            seed=seed,
            version=version,
            config=config,
            role_manifest_table=role_manifest_table,
            existing_relationships=existing_relationships,
            rule_catalog_l0=rule_catalog_l0,
            progress_cb=_progress,
        )
        with pathlib.Path(result_path).open("wb") as f:
            pickle.dump(("ok", result), f)
    except Exception as exc:
        with pathlib.Path(result_path).open("wb") as f:
            pickle.dump(("error", f"{type(exc).__name__}: {exc}"), f)
    finally:
        try:
            progress_queue.put(None)  # sentinel
        except Exception:
            pass


def _level1_error_block(existing: dict, error_msg: str) -> dict:
    return {
        "functional_dependencies": existing.get("functional_dependencies", []),
        "probabilistic_dependencies": [],
        "denial_constraints": [],
        "conditional_dependencies": [],
        "level1_meta": {
            "error": error_msg,
            "families_run": [],
            "families_skipped": [],
        },
    }


def discover_level1_safe(
    arrow_table: Any,
    structural: dict,
    table_id: str,
    *,
    seed: int,
    version: str,
    config: Level1Config | None = None,
    role_manifest_table: dict | None = None,
    existing_relationships: dict | None = None,
    rule_catalog_l0: dict | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Run discover_level1 in a subprocess to isolate Desbordante segfaults.

    Returns the same augmentation dict as discover_level1. If the subprocess
    crashes (SIGSEGV → non-zero exit code), returns the existing relationships
    unchanged with a ``level1_meta["error"]`` entry so the rest of the pipeline
    is unaffected.
    """
    import pickle
    import tempfile

    import pyarrow as pa
    import pyarrow.ipc as pa_ipc

    cfg = config or Level1Config()
    existing = existing_relationships or {}

    sink = pa.BufferOutputStream()
    writer = pa_ipc.new_stream(sink, arrow_table.schema)
    writer.write_table(arrow_table)
    writer.close()
    arrow_ipc_bytes = sink.getvalue().to_pybytes()

    fd_raw, result_path = tempfile.mkstemp(suffix=".pkl", prefix="l1_result_")
    os.close(fd_raw)

    timeout = cfg.time_budget_s + 180

    try:
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()

        proc = ctx.Process(
            target=_discover_level1_worker,
            args=(
                arrow_ipc_bytes,
                structural,
                table_id,
                seed,
                version,
                cfg,
                role_manifest_table,
                existing,
                rule_catalog_l0,
                result_path,
                q,
            ),
            daemon=True,
        )
        proc.start()

        deadline = time.perf_counter() + timeout
        sentinel_seen = False
        while not sentinel_seen:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                proc.terminate()
                proc.join(10)
                if proc.is_alive():
                    proc.kill()
                return _level1_error_block(
                    existing,
                    f"Level 1 timed out after {timeout}s.",
                )
            try:
                msg = q.get(timeout=min(0.5, remaining))
                if msg is None:
                    sentinel_seen = True
                elif progress_cb is not None:
                    progress_cb(msg)
            except Exception:
                if not proc.is_alive():
                    break

        proc.join(30)

        if proc.exitcode != 0:
            return _level1_error_block(
                existing,
                f"Level 1 subprocess exited with code {proc.exitcode} "
                "(Desbordante segfault). Results from other sub-stages are intact.",
            )

        if not pathlib.Path(result_path).exists() or pathlib.Path(result_path).stat().st_size == 0:
            return _level1_error_block(existing, "Level 1 subprocess produced no output.")

        with pathlib.Path(result_path).open("rb") as f:
            status, payload = pickle.load(f)

        if status == "ok":
            return payload
        return _level1_error_block(existing, str(payload))

    except Exception as exc:
        return _level1_error_block(existing, f"{type(exc).__name__}: {exc}")
    finally:
        try:
            pathlib.Path(result_path).unlink()
        except OSError:
            pass
