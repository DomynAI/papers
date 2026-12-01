# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for Stage 2 masking detectors."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dateutil import parser as date_parser

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATETIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+\-]\d{2}:?\d{2})?")
_EMAIL_RE = re.compile(r"[\w.\-+]+@[\w\-]+(?:\.[\w\-]+)+")
_URL_RE = re.compile(r"https?://[^\s]+")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_INTEGER_STRING_RE = re.compile(r"^-?\d+$")
_DECIMAL_STRING_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_PHONE_RE = re.compile(r"(?:\+\d{1,3})?\s?\(?\d{2,4}\)?[\s\-]?\d{2,4}[\s\-]?\d{2,4}")
_POSTAL_CODE_BANK: dict[str, re.Pattern[str]] = {
    "US": re.compile(r"\d{5}(?:-\d{4})?"),
    "UK": re.compile(r"[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}"),
    "FR": re.compile(r"\d{5}"),
    "DE": re.compile(r"\d{5}"),
    "JP": re.compile(r"\d{3}-\d{4}"),
    "CA": re.compile(r"[A-Z]\d[A-Z][ -]?\d[A-Z]\d"),
}
_BOOLEAN_VALUES = frozenset(
    {
        "true",
        "false",
        "1",
        "0",
        "yes",
        "no",
        "y",
        "n",
        "t",
        "f",
    }
)


def _data_dir() -> Path:
    return Path(__file__).parents[2] / "profiling" / "data"


@lru_cache(maxsize=1)
def load_iso_sets() -> tuple[frozenset[str], frozenset[str]]:
    """Return the ISO 4217 currency codes and ISO 3166 country codes."""
    data_dir = _data_dir()
    iso4217 = frozenset(json.loads((data_dir / "iso4217.json").read_text()))
    iso3166 = frozenset(json.loads((data_dir / "iso3166.json").read_text()))
    return iso4217, iso3166


def value_as_str(value: Any) -> str:
    """Return a value as text, decoding bytes as UTF-8; None becomes an empty string."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def normalize_text(value: Any) -> str:
    """Return a value as stripped text."""
    return value_as_str(value).strip()


def parse_float(value: Any) -> float | None:
    """Return a value as a float, or None if it is not a number or is NaN."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(number):
        return None
    return number


def is_date_parseable(value: Any) -> bool:
    """Return True if the value parses as a date between the years 1900 and 2300."""
    text = normalize_text(value)
    if not text:
        return False
    try:
        parsed = date_parser.parse(text)
    except (TypeError, ValueError, OverflowError):
        return False
    return 1900 <= parsed.year <= 2300


def postal_match(value: Any) -> bool:
    """Return True if the value matches any known postal-code format."""
    text = normalize_text(value).upper()
    return any(regex.fullmatch(text) is not None for regex in _POSTAL_CODE_BANK.values())


def code_membership(value: Any, expected_lengths: set[int], allowed: frozenset[str]) -> bool:
    """Return True if the value is an alphabetic code of an expected length in the allowed set."""
    text = normalize_text(value).upper()
    return len(text) in expected_lengths and text.isalpha() and text in allowed


def bool_match(value: Any) -> bool:
    """Return True if the value is a recognised boolean spelling."""
    return normalize_text(value).lower() in _BOOLEAN_VALUES


def get_pattern_checker(semantic_type: str) -> Callable[[Any], bool] | None:
    """Return the format check for a semantic type, or None if the type has no check."""
    iso4217, iso3166 = load_iso_sets()
    pattern_map: dict[str, Callable[[Any], bool]] = {
        "date": lambda v: _DATE_RE.fullmatch(normalize_text(v)) is not None and is_date_parseable(v),
        "datetime": lambda v: _DATETIME_RE.fullmatch(normalize_text(v)) is not None and is_date_parseable(v),
        "timestamp": lambda v: _DATETIME_RE.fullmatch(normalize_text(v)) is not None and is_date_parseable(v),
        "email": lambda v: _EMAIL_RE.fullmatch(normalize_text(v)) is not None,
        "url": lambda v: _URL_RE.fullmatch(normalize_text(v)) is not None,
        "uuid": lambda v: _UUID_RE.fullmatch(normalize_text(v)) is not None,
        "integer_string": lambda v: _INTEGER_STRING_RE.fullmatch(normalize_text(v)) is not None,
        "decimal_string": lambda v: _DECIMAL_STRING_RE.fullmatch(normalize_text(v)) is not None,
        "currency_code": lambda v: code_membership(v, {3}, iso4217),
        "country_code": lambda v: code_membership(v, {2, 3}, iso3166),
        "postal_code": postal_match,
        "phone": lambda v: _PHONE_RE.fullmatch(normalize_text(v)) is not None,
        "boolean": bool_match,
        "latitude": lambda v: _in_numeric_range(v, -90.0, 90.0),
        "longitude": lambda v: _in_numeric_range(v, -180.0, 180.0),
    }
    return pattern_map.get(semantic_type)


def _in_numeric_range(value: Any, lower: float, upper: float) -> bool:
    number = parse_float(value)
    return number is not None and lower <= number <= upper


def string_series(values: pd.Series) -> pd.Series:
    """Return the series with every value converted to text."""
    return values.map(value_as_str)


def flag_rows_by_unique_value(series: pd.Series, predicate_bad: Callable[[Any], bool]) -> pd.Index:
    """Row labels where the value is non-null and ``predicate_bad(value)`` is True.

    ``predicate_bad`` is evaluated once per *distinct* value (then broadcast with
    a vectorised ``isin``), so a column with few distinct values costs a few
    predicate calls instead of one per row. Equivalent to iterating every cell
    because the predicate is a pure function of the value.
    """
    notna = series.notna()
    if not bool(notna.any()):
        return series.index[:0]  # pyright: ignore[reportReturnType]
    uniq = pd.unique(series[notna])
    bad = [v for v in uniq if predicate_bad(v)]
    if not bad:
        return series.index[:0]  # pyright: ignore[reportReturnType]
    return series.index[notna & series.isin(bad)]  # pyright: ignore[reportReturnType]


def edit_distance(left: str, right: str) -> int:
    """Return the Levenshtein distance between two strings."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (char_left != char_right)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]
