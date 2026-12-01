"""The rule engine: predicate routing and violation detection on a small table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from verity_builder.execution.engine import classify_predicate
from verity_builder.execution.predicate_eval import PredicateEvalError, evaluate


@pytest.mark.parametrize(
    ("predicate", "executor"),
    [
        ("", "none"),
        ("age >= 0", "sql_row"),
        ("FD({city} -> zip)", "fd"),
        ("COUNT(*) = COUNT(DISTINCT id)", "uniqueness"),
        ("COUNT(DISTINCT country) <= 4", "cardinality"),
        ("COUNT(x) > 1", "aggregate_other"),
    ],
)
def test_classify_predicate(predicate: str, executor: str) -> None:
    assert classify_predicate(predicate) == executor


@pytest.fixture
def people(tmp_path: Path) -> dict[str, Path]:
    path = tmp_path / "people.parquet"
    pd.DataFrame({"row_id": [0, 1, 2, 3], "age": [34, -1, 51, None], "name": ["a", "b", "c", "d"]}).to_parquet(path)
    return {"people": path}


def test_sql_predicate_returns_violating_rows(people: dict[str, Path]) -> None:
    violations = evaluate("age >= 0", people, "age", known_tables={"people"})
    assert violations == frozenset({(1, "age")})


def test_python_predicate_returns_violating_rows(people: dict[str, Path]) -> None:
    violations = evaluate("age < 50", people, "age", is_python=True)
    assert (2, "age") in violations
    assert (0, "age") not in violations


def test_unsafe_sql_is_rejected(people: dict[str, Path]) -> None:
    with pytest.raises(PredicateEvalError):
        evaluate("1=1; DROP TABLE people", people, "age", known_tables={"people"})
