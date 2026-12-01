# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Level 1 — Desbordante engine wrapper.

Isolates every version-specific Desbordante API quirk in one file so the five
family modules (fd, afd, pfd, dc, cfd) share a single, deterministic `load_data → execute
→ get_*` lifecycle.

Installed API, probed on this pin (probe again before changing the Desbordante version):

    desbordante == 2.4.1   (importlib.metadata; the module exposes no __version__)
    desbordante.fd.algorithms  : Aid DFD Default Depminer EulerFD FDep FUN
                                 FastFDs FdMine HyFD PFDTane Pyro Tane
    desbordante.afd.algorithms : Default Pyro Tane
    desbordante.pfd.algorithms : Default PFDTane
    desbordante.dc.algorithms  : Default FastADC

The class names the family modules use (HyFD / Pyro / PFDTane / FastADC) all
exist in this build. `load_data(table=<pandas.DataFrame>)`
works directly on 2.4.1 — the CSV fallback below is kept only for builds whose
bindings reject a DataFrame.

The column-type router (router.py) is built from the `structural` profile, not
the role manifest, because roles are only assigned in Stage 3.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

# Desbordante seed options map to a C++ signed 32-bit int; derived HMAC
# sub-seeds are 64-bit. Clamp into the non-negative signed-32-bit range.
_SEED_MODULUS = 2**31 - 1


def clamp_seed(seed: int) -> int:
    """Map an arbitrary int deterministically into Desbordante's seed range."""
    return int(seed) % _SEED_MODULUS


def desbordante_version() -> str | None:
    """Installed Desbordante version string, or None if not importable."""
    try:
        import importlib.metadata as _md

        return _md.version("desbordante")
    except Exception:
        return None


# Map family name → (module path, modern class name). Probed once by
# available_families(). A missing module/class means that family is unavailable
# in the installed build and the owning step takes its graceful-skip branch.
_FAMILY_CLASSES: dict[str, tuple[str, str]] = {
    "FD": ("desbordante.fd.algorithms", "HyFD"),
    "AFD": ("desbordante.afd.algorithms", "Pyro"),
    "PFD": ("desbordante.pfd.algorithms", "PFDTane"),
    "DC": ("desbordante.dc.algorithms", "FastADC"),
}


def available_families() -> dict[str, bool]:
    """Probe which family algorithm classes import successfully (cached-free).

    CFD is derived from AFD slicing (cfd.py), so its availability tracks AFD.
    """
    import importlib

    out: dict[str, bool] = {}
    for family, (mod_path, cls_name) in _FAMILY_CLASSES.items():
        try:
            mod = importlib.import_module(mod_path)
            out[family] = hasattr(mod, cls_name)
        except Exception:
            out[family] = False
    out["CFD"] = out.get("AFD", False)
    return out


def _coerce_cell(value: Any) -> str:
    """Stable string token for one cell (Desbordante equality semantics).

    floats via repr-stable formatting (locale-free), NaN/None → "", booleans →
    "True"/"False", datetimes → ISO-8601, everything else → str().
    """
    if value is None:
        return ""
    # pandas/NumPy float NaN
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        # repr() round-trips a float exactly and is locale-independent.
        return repr(value)
    if isinstance(value, bool):
        return "True" if value else "False"
    # Datetime-like (pandas.Timestamp, datetime.datetime/date) all expose isoformat.
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        try:
            return iso()  # pyright: ignore[reportReturnType]
        except Exception:
            pass
    try:
        # Catches pandas.NaT and numpy nan that slipped past the float check.
        import pandas as pd  # local import keeps engine import cheap

        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value)


def coerce_to_string_frame(df: Any) -> Any:
    """Return a copy of `df` with every value coerced to a stable string token.

    Desbordante treats every value as a string for equality, so the coercion is
    done once here. Numeric *comparison* predicates needed by DC are
    handled separately in dc.py; for FD/AFD/PFD equality semantics string tokens
    are correct.
    """
    # DataFrame.map is the modern (pandas >= 2.1) elementwise apply; applymap is
    # the deprecated alias kept for pandas 2.0.
    elementwise = getattr(df, "map", None) or df.applymap
    return elementwise(_coerce_cell)


class DesbordanteSession:
    """Single-table Desbordante run. Isolates all version-specific API quirks.

    One session is created per ``(table, masked-or-raw view)`` and reused across
    families so the table is materialised (string-coerced) exactly once. The only
    source of randomness is the passed ``seed``.
    """

    def __init__(
        self,
        df: Any,
        seed: int,
        *,
        tmp_dir: Path | None = None,
        threads: int | None = None,
    ) -> None:
        """Prepare a session over one table.

        Args:
            df: The table as a pandas frame.
            seed: Run seed, passed to algorithms that take one.
            tmp_dir: Folder for the temporary CSV used when direct loading fails.
            threads: Thread count for algorithms that take one.
        """
        self._seed = int(seed)
        self._tmp_dir = Path(tmp_dir) if tmp_dir is not None else None
        self._threads = threads
        # Keep the raw frame for support/group stats that must see real nulls
        # (string coercion maps NaN → "", which would distort those counts).
        self._raw_df = df
        # Materialise the string view once; shared across every run() call.
        self._string_df = coerce_to_string_frame(df)
        # Cache which load strategy worked so the second family doesn't re-probe.
        self._load_mode: str | None = None

    @property
    def seed(self) -> int:
        """Return the run seed."""
        return self._seed

    @property
    def column_names(self) -> list[str]:
        """Loaded column order — the index→name mapping Desbordante results use.

        Desbordante reports FD/AFD/DC columns as integer indices into the loaded
        table; the engine loads columns in the DataFrame's order (alphabetical,
        set by the caller), so this list is the authoritative mapping.
        """
        return list(self._string_df.columns)

    @property
    def raw_frame(self) -> Any:
        """The original (un-coerced) DataFrame, for null-aware support stats."""
        return self._raw_df

    @property
    def string_frame(self) -> Any:
        """The string-coerced view Desbordante actually sees (NaN → '').

        Used by callers that need a verifier loaded on the *same* representation
        the discovery algorithm ran on, such as the AFD g1 verifier.
        """
        return self._string_df

    def _load(self, algo: Any) -> None:
        """Load the cached string frame into `algo` using the cached strategy.

        Strategy order (try once, then remember):
          1. algo.load_data(table=df)                  # pandas-direct (preferred)
          2. deterministic temp CSV, then
             algo.load_data(table=(path, ',', True))
        """
        if self._load_mode in (None, "pandas"):
            try:
                algo.load_data(table=self._string_df)
                self._load_mode = "pandas"
                return
            except Exception:
                if self._load_mode == "pandas":
                    raise
                # fall through to CSV on first-probe failure

        csv_path = self._write_temp_csv()
        algo.load_data(table=(str(csv_path), ",", True))
        self._load_mode = "csv"

    def _write_temp_csv(self) -> Path:
        """Write the string frame to a deterministic CSV in `tmp_dir`, or the working directory.

        Fixed formatting: comma sep, header row, '\\n' line endings, NaN already
        coerced to ''. Written outside the OS temp folder so a crashed run leaves a
        diagnosable artefact; `cleanup` deletes it when `tmp_dir` is set.
        """
        base = self._tmp_dir if self._tmp_dir is not None else Path()
        base.mkdir(parents=True, exist_ok=True)
        csv_path = base / "level1_table.csv"
        self._string_df.to_csv(csv_path, index=False, lineterminator="\n", na_rep="")
        return csv_path

    def run(self, algo: Any, **execute_kwargs: Any) -> Any:
        """Load the table into `algo`, execute, and return `algo` for get_*().

        The caller pulls results off the returned algorithm object
        (e.g. ``.get_fds()``). The ``seed`` is injected automatically when the
        algorithm advertises a ``seed`` option, unless the caller overrode it.
        """
        self._load(algo)

        if "seed" not in execute_kwargs:
            try:
                if "seed" in set(algo.get_possible_options()):
                    execute_kwargs["seed"] = self._seed
            except Exception:
                pass

        if "seed" in execute_kwargs and execute_kwargs["seed"] is not None:
            execute_kwargs["seed"] = clamp_seed(execute_kwargs["seed"])

        # Inject the thread cap when set (prevents CPU oversubscription when
        # multiple experiments run in parallel; HyFD and Pyro both expose this).
        if self._threads is not None and "threads" not in execute_kwargs:
            try:
                if "threads" in set(algo.get_possible_options()):
                    execute_kwargs["threads"] = self._threads
            except Exception:
                pass

        algo.execute(**execute_kwargs)
        return algo

    def cleanup(self) -> None:
        """Remove the deterministic temp CSV and its empty folder (no-op without `tmp_dir`)."""
        if self._tmp_dir is None:
            return
        csv_path = self._tmp_dir / "level1_table.csv"
        try:
            if csv_path.exists():
                csv_path.unlink()
            # Remove the folder only if it is now empty.
            if self._tmp_dir.exists() and not any(self._tmp_dir.iterdir()):
                self._tmp_dir.rmdir()
        except OSError:
            pass

    def __enter__(self) -> DesbordanteSession:
        """Return the session itself."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Remove the session's temporary files."""
        self.cleanup()
