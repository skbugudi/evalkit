"""`scope` — restricting a check to named cases.

The whole point of the feature is per-query gating without every client
reimplementing it, so the tests are mostly about the two ways a scoped check can
lie: naming a case that does not exist, and passing on cases it never evaluated.
"""

from __future__ import annotations

import pytest

from evalkit.checks import CheckError, CheckSpec, load_checks
from evalkit.runner import QueryResult


def spec(**kw: object) -> CheckSpec:
    base: dict[str, object] = {
        "id": "controls_hold",
        "metric": "ndcg@3",
        "op": ">=",
        "threshold": 1.0,
        "vs_baseline": None,
    }
    base.update(kw)
    return CheckSpec(**base)  # type: ignore[arg-type]


def rows(*ids: str) -> list[QueryResult]:
    return [QueryResult(query_id=i, retrieved=[], metrics={"ndcg@3": 1.0}) for i in ids]


# ── the field itself ──────────────────────────────────────────────────────


def test_scope_defaults_to_none_meaning_every_case() -> None:
    assert spec().scope is None


def test_scope_is_stored_as_a_tuple_so_the_spec_stays_frozen() -> None:
    s = spec(scope=["a", "b"])
    assert s.scope == ("a", "b")
    with pytest.raises(AttributeError):
        s.scope = ("c",)  # type: ignore[misc]


def test_empty_scope_is_refused() -> None:
    # The vacuous-pass case: matches nothing, gates nothing, reads as coverage.
    with pytest.raises(CheckError, match="empty scope"):
        spec(scope=[])


def test_scope_with_a_blank_case_id_is_refused() -> None:
    with pytest.raises(CheckError, match="empty case id"):
        spec(scope=["a", "  "])


def test_repeated_case_in_scope_is_refused() -> None:
    # A repeat would weight that case twice in the aggregate.
    with pytest.raises(CheckError, match="repeats a"):
        spec(scope=["a", "b", "a"])


def test_scope_appears_in_describe() -> None:
    assert "over 2 case(s)" in spec(scope=["a", "b"]).describe()


# ── select: the run-time half ─────────────────────────────────────────────


def test_unscoped_check_selects_every_row() -> None:
    assert len(spec().select(rows("a", "b", "c"))) == 3


def test_scoped_check_selects_only_its_cases_in_run_order() -> None:
    got = spec(scope=["c", "a"]).select(rows("a", "b", "c"))
    assert [r.query_id for r in got] == ["a", "c"]


def test_scoped_check_raises_when_a_named_case_produced_no_row() -> None:
    # The arvo case: a control fell over on a 429 and was dropped by the runner.
    # Evaluating the survivors would report the same green as a full pass.
    with pytest.raises(CheckError, match="produced no result: b"):
        spec(scope=["a", "b"]).select(rows("a"))


def test_scoped_check_raises_when_it_matches_nothing_at_all() -> None:
    with pytest.raises(CheckError, match="produced no result"):
        spec(scope=["x"]).select(rows("a", "b"))


def test_unscoped_check_raises_on_an_empty_run() -> None:
    # Otherwise a run that collected zero cases passes every unscoped check.
    with pytest.raises(CheckError, match="no cases"):
        spec().select([])


def test_coverage_reports_what_was_actually_evaluated() -> None:
    assert spec(scope=["a", "b"]).coverage(rows("a", "b", "c")) == "2/2 cases"
    assert spec().coverage(rows("a", "b", "c")) == "3/3 cases"


# ── load: unknown ids fail at config time, not mid-run ────────────────────

CONFIG = """
checks:
  - id: controls_hold
    metric: ndcg@3
    scope: [cp-surry-any, cp-newtown-pub]
    op: ">="
    threshold: 1.0
  - id: no_regression
    metric: ndcg@3
    vs_baseline: no_significant_regression
"""


def test_scope_loads_from_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "checks.yaml"
    path.write_text(CONFIG)
    specs = load_checks(path)
    assert specs[0].scope == ("cp-surry-any", "cp-newtown-pub")
    assert specs[1].scope is None


def test_unknown_case_id_raises_at_load_when_ids_are_supplied(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "checks.yaml"
    path.write_text(CONFIG)
    with pytest.raises(CheckError, match="do not exist: cp-newtown-pub"):
        load_checks(path, known_case_ids={"cp-surry-any"})


def test_known_case_ids_is_optional(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # A client without a golden set loaded yet must still be able to read config.
    path = tmp_path / "checks.yaml"
    path.write_text(CONFIG)
    assert len(load_checks(path)) == 2


def test_all_scoped_ids_known_loads_clean(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "checks.yaml"
    path.write_text(CONFIG)
    specs = load_checks(
        path, known_case_ids={"cp-surry-any", "cp-newtown-pub", "other"}
    )
    assert len(specs) == 2


def test_empty_scope_in_yaml_is_refused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "checks.yaml"
    path.write_text(
        'checks:\n  - id: c\n    metric: m\n    scope: []\n    op: ">="\n    threshold: 1.0\n'
    )
    with pytest.raises(CheckError, match="empty scope"):
        load_checks(path)


def test_scope_works_on_a_baseline_check_too(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # scope is orthogonal to the threshold/baseline either-or.
    path = tmp_path / "checks.yaml"
    path.write_text(
        "checks:\n  - id: c\n    metric: ndcg@3\n    scope: [a]\n"
        "    vs_baseline: no_significant_regression\n"
    )
    assert load_checks(path)[0].scope == ("a",)
