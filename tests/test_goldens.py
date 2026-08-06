"""Golden loading: all three formats, and every malformed input raises."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evalkit.goldens import (
    GoldenCase,
    GoldenError,
    GoldenSet,
    load_goldens,
)

ROWS: list[dict[str, Any]] = [
    {"id": "q1", "query": "cheap pasta", "expected": ["v1", "v2"]},
    {
        "id": "q2",
        "query": "date night",
        "expected": ["v3"],
        "context": {"suburb": "Bondi"},
    },
]


def write_jsonl(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


# ─── GoldenSet ───────────────────────────────────────────────────────────────


def test_set_is_iterable_sized_and_indexable_by_id() -> None:
    gs = GoldenSet([GoldenCase(id="a", query="q"), GoldenCase(id="b", query="q")])
    assert len(gs) == 2
    assert [c.id for c in gs] == ["a", "b"]
    assert gs.get("b").id == "b"


def test_missing_id_lookup_raises() -> None:
    gs = GoldenSet([GoldenCase(id="a", query="q")])
    with pytest.raises(KeyError, match="no case with id 'zz'"):
        gs.get("zz")


def test_duplicate_ids_raise_at_construction() -> None:
    """A duplicate id would silently overwrite a case and change every score."""
    with pytest.raises(GoldenError, match="duplicate case id 'a'"):
        GoldenSet([GoldenCase(id="a", query="q"), GoldenCase(id="a", query="other")])


def test_relevant_raises_on_a_text_golden() -> None:
    case = GoldenCase(id="a", query="q", expected="some text")
    with pytest.raises(GoldenError, match="expected a set of relevant ids"):
        _ = case.relevant


# ─── jsonl ───────────────────────────────────────────────────────────────────


def test_jsonl_round_trip(tmp_path: Path) -> None:
    gs = load_goldens(write_jsonl(tmp_path, ROWS))
    assert len(gs) == 2
    assert gs.get("q1").expected == {"v1", "v2"}
    assert gs.get("q2").context["suburb"] == "Bondi"


def test_jsonl_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(ROWS[0]) + "\n\n" + json.dumps(ROWS[1]) + "\n")
    assert len(load_goldens(path)) == 2


def test_jsonl_invalid_json_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text('{"id": "a", "query": "q"}\n{not json}\n')
    with pytest.raises(GoldenError, match=r"g\.jsonl:2: invalid JSON"):
        load_goldens(path)


def test_missing_required_field_raises(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path, [{"id": "a"}])
    with pytest.raises(GoldenError, match="missing required field\\(s\\): query"):
        load_goldens(path)


def test_unknown_keys_are_preserved_as_context(tmp_path: Path) -> None:
    """A golden may carry per-case data the target needs; don't drop it."""
    path = write_jsonl(tmp_path, [{"id": "a", "query": "q", "craving": "ramen"}])
    assert load_goldens(path).get("a").context["craving"] == "ramen"


def test_non_string_expected_ids_are_rejected(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path, [{"id": "a", "query": "q", "expected": [1, 2]}])
    with pytest.raises(GoldenError, match="must all be strings"):
        load_goldens(path)


def test_expected_of_wrong_type_is_rejected(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path, [{"id": "a", "query": "q", "expected": {"a": 1}}])
    with pytest.raises(GoldenError, match="must be a list of ids, a string, or null"):
        load_goldens(path)


def test_text_and_null_expected_are_both_allowed(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path,
        [{"id": "a", "query": "q", "expected": "an answer"}, {"id": "b", "query": "q"}],
    )
    gs = load_goldens(path)
    assert gs.get("a").expected == "an answer"
    assert gs.get("b").expected is None


# ─── yaml / csv ──────────────────────────────────────────────────────────────


def test_yaml_accepts_a_bare_list(tmp_path: Path) -> None:
    path = tmp_path / "g.yaml"
    path.write_text("- id: a\n  query: q\n  expected: [v1]\n")
    assert load_goldens(path).get("a").expected == {"v1"}


def test_yaml_accepts_a_cases_mapping(tmp_path: Path) -> None:
    path = tmp_path / "g.yml"
    path.write_text("cases:\n  - id: a\n    query: q\n")
    assert len(load_goldens(path)) == 1


def test_yaml_of_the_wrong_shape_raises(tmp_path: Path) -> None:
    path = tmp_path / "g.yaml"
    path.write_text("just: a mapping\n")
    with pytest.raises(GoldenError, match="expected a list of cases"):
        load_goldens(path)


def test_csv_splits_expected_on_pipes(tmp_path: Path) -> None:
    path = tmp_path / "g.csv"
    path.write_text("id,query,expected\na,cheap pasta,v1|v2\nb,date night,\n")
    gs = load_goldens(path)
    assert gs.get("a").expected == {"v1", "v2"}
    assert gs.get("b").expected is None


# ─── dispatch ────────────────────────────────────────────────────────────────


def test_loader_is_inferred_from_suffix_and_can_be_overridden(tmp_path: Path) -> None:
    path = tmp_path / "g.txt"
    path.write_text(json.dumps(ROWS[0]) + "\n")
    with pytest.raises(GoldenError, match="cannot infer a loader"):
        load_goldens(path)
    assert len(load_goldens(path, loader="jsonl")) == 1


def test_missing_file_raises_before_any_loader_runs(tmp_path: Path) -> None:
    with pytest.raises(GoldenError, match="golden file not found"):
        load_goldens(tmp_path / "nope.jsonl")


# ─── fixes from code review ──────────────────────────────────────────────────


def test_a_file_that_loads_zero_cases_raises(tmp_path: Path) -> None:
    """Almost always a wrong path or truncated file; scoring against nothing
    is never what was intended."""
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(GoldenError, match="loaded 0 cases"):
        load_goldens(path)


def test_an_empty_set_built_in_code_is_still_allowed() -> None:
    assert len(GoldenSet([])) == 0


def test_a_zero_id_is_valid_and_not_reported_as_missing(tmp_path: Path) -> None:
    """Truthiness rejected id=0 and named the wrong problem."""
    path = write_jsonl(tmp_path, [{"id": 0, "query": "q"}])
    assert load_goldens(path).get("0").id == "0"


def test_a_blank_query_is_rejected(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path, [{"id": "a", "query": "   "}])
    with pytest.raises(GoldenError, match="missing required field\\(s\\): query"):
        load_goldens(path)


def test_a_ragged_csv_row_raises_instead_of_making_a_none_key(tmp_path: Path) -> None:
    """csv.DictReader parks surplus columns under a None key, which would break
    JSON serialisation of the run artifact."""
    path = tmp_path / "g.csv"
    path.write_text("id,query\na,q,surplus\n")
    with pytest.raises(GoldenError, match="more columns than headers"):
        load_goldens(path)


def test_a_context_key_colliding_with_a_top_level_field_raises(tmp_path: Path) -> None:
    """Previously setdefault() silently discarded the top-level value."""
    path = write_jsonl(
        tmp_path, [{"id": "a", "query": "q", "k": "top", "context": {"k": "ctx"}}]
    )
    with pytest.raises(GoldenError, match="appears both as a top-level field"):
        load_goldens(path)
