"""CheckSpec and its YAML loader.

The load-bearing rule these tests pin down: a check declares **either** a fixed
threshold **or** a comparison against a baseline, never both and never neither.
A check that declares neither is a line in a config file that gates nothing —
the worst failure mode for this package, because it reads as coverage.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from evalkit.checks import (
    OPS,
    VS_BASELINE_MODES,
    CheckError,
    CheckSpec,
    compare,
    load_checks,
)


def write(tmp_path: Path, body: str, name: str = "checks.yaml") -> Path:
    path = tmp_path / name
    path.write_text(body)
    return path


# ─── the either/or invariant ─────────────────────────────────────────────────


def test_a_threshold_check_needs_op_and_threshold() -> None:
    spec = CheckSpec(
        id="recall_floor",
        metric="recall@10",
        op=">=",
        threshold=0.6,
        vs_baseline=None,
    )
    assert spec.is_threshold
    assert not spec.is_baseline


def test_a_baseline_check_needs_neither_op_nor_threshold() -> None:
    spec = CheckSpec(
        id="no_regression",
        metric="ndcg@10",
        op=None,
        threshold=None,
        vs_baseline="no_significant_regression",
    )
    assert spec.is_baseline
    assert not spec.is_threshold


def test_declaring_both_modes_raises() -> None:
    with pytest.raises(CheckError, match="either"):
        CheckSpec(
            id="both",
            metric="recall@10",
            op=">=",
            threshold=0.6,
            vs_baseline="no_significant_regression",
        )


def test_declaring_neither_mode_raises() -> None:
    """The dangerous one: a check that gates nothing but reads as coverage."""
    with pytest.raises(CheckError, match="either"):
        CheckSpec(
            id="empty", metric="recall@10", op=None, threshold=None, vs_baseline=None
        )


def test_an_op_without_a_threshold_raises() -> None:
    with pytest.raises(CheckError, match="threshold"):
        CheckSpec(
            id="half", metric="recall@10", op=">=", threshold=None, vs_baseline=None
        )


def test_a_threshold_without_an_op_raises() -> None:
    with pytest.raises(CheckError, match="op"):
        CheckSpec(
            id="half", metric="recall@10", op=None, threshold=0.6, vs_baseline=None
        )


# ─── field validation ────────────────────────────────────────────────────────


def test_an_unknown_op_raises_and_names_the_valid_ones() -> None:
    with pytest.raises(CheckError) as exc:
        CheckSpec(id="c", metric="m", op="!=", threshold=0.6, vs_baseline=None)
    for op in OPS:
        assert op in str(exc.value)


def test_an_unknown_baseline_mode_raises() -> None:
    with pytest.raises(CheckError, match="no_significant_regression"):
        CheckSpec(id="c", metric="m", op=None, threshold=None, vs_baseline="better")


def test_an_unknown_level_raises() -> None:
    with pytest.raises(CheckError, match="level"):
        CheckSpec(
            id="c", metric="m", op=">=", threshold=0.1, vs_baseline=None, level="fatal"
        )


def test_alpha_outside_zero_to_one_raises() -> None:
    with pytest.raises(CheckError, match="alpha"):
        CheckSpec(
            id="c",
            metric="m",
            op=None,
            threshold=None,
            vs_baseline="no_significant_regression",
            alpha=1.5,
        )


def test_an_empty_id_or_metric_raises() -> None:
    with pytest.raises(CheckError, match="id"):
        CheckSpec(id="", metric="m", op=">=", threshold=0.1, vs_baseline=None)
    with pytest.raises(CheckError, match="metric"):
        CheckSpec(id="c", metric="", op=">=", threshold=0.1, vs_baseline=None)


def test_defaults_are_block_at_alpha_005() -> None:
    spec = CheckSpec(
        id="c",
        metric="m",
        op=None,
        threshold=None,
        vs_baseline="no_significant_regression",
    )
    assert spec.alpha == 0.05
    assert spec.level == "block"
    assert spec.blocking


def test_a_warn_check_does_not_block() -> None:
    spec = CheckSpec(
        id="c", metric="m", op=">=", threshold=0.1, vs_baseline=None, level="warn"
    )
    assert not spec.blocking


def test_a_spec_is_immutable() -> None:
    spec = CheckSpec(id="c", metric="m", op=">=", threshold=0.1, vs_baseline=None)
    with pytest.raises(FrozenInstanceError):
        spec.threshold = 0.9  # type: ignore[misc]


# ─── the YAML loader ─────────────────────────────────────────────────────────


GOOD = """
checks:
  - id: recall_floor
    metric: recall@10
    op: ">="
    threshold: 0.60
  - id: p95_ceiling
    metric: latency_p95
    op: "<="
    threshold: 800
    level: warn
  - id: no_ndcg_regression
    metric: ndcg@10
    vs_baseline: no_significant_regression
    alpha: 0.01
"""


def test_loads_a_mixed_config(tmp_path: Path) -> None:
    specs = load_checks(write(tmp_path, GOOD))
    assert [s.id for s in specs] == [
        "recall_floor",
        "p95_ceiling",
        "no_ndcg_regression",
    ]
    assert specs[0].threshold == 0.6
    assert specs[1].level == "warn"
    assert specs[2].alpha == 0.01
    assert specs[2].is_baseline


def test_loads_a_bare_list_too(tmp_path: Path) -> None:
    body = '- id: c\n  metric: recall@10\n  op: ">="\n  threshold: 0.5\n'
    assert len(load_checks(write(tmp_path, body))) == 1


def test_a_duplicate_check_id_raises(tmp_path: Path) -> None:
    body = (
        GOOD
        + '  - id: recall_floor\n    metric: recall@1\n    op: ">="\n    threshold: 0.1\n'
    )
    with pytest.raises(CheckError, match="duplicate"):
        load_checks(write(tmp_path, body))


def test_an_unknown_key_raises_rather_than_being_ignored(tmp_path: Path) -> None:
    """A typo'd key that loads silently produces a check that gates the wrong
    thing — the same failure the either/or rule exists to prevent."""
    body = '- id: c\n  metric: recall@10\n  op: ">="\n  treshold: 0.5\n'
    with pytest.raises(CheckError, match="treshold"):
        load_checks(write(tmp_path, body))


def test_a_config_with_no_checks_raises(tmp_path: Path) -> None:
    with pytest.raises(CheckError, match="0 checks"):
        load_checks(write(tmp_path, "checks: []\n"))


def test_a_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CheckError, match="not found"):
        load_checks(tmp_path / "nope.yaml")


def test_the_either_or_rule_holds_through_the_loader(tmp_path: Path) -> None:
    body = (
        '- id: c\n  metric: recall@10\n  op: ">="\n  threshold: 0.5\n'
        "  vs_baseline: no_significant_regression\n"
    )
    with pytest.raises(CheckError, match="either"):
        load_checks(write(tmp_path, body))


def test_alpha_on_a_threshold_check_raises(tmp_path: Path) -> None:
    """alpha only means something against a baseline. Accepting it on a
    threshold check would silently ignore a number the author wrote down."""
    body = '- id: c\n  metric: recall@10\n  op: ">="\n  threshold: 0.5\n  alpha: 0.01\n'
    with pytest.raises(CheckError, match="alpha"):
        load_checks(write(tmp_path, body))


def test_an_unregistered_metric_name_still_loads(tmp_path: Path) -> None:
    """Resolution is the gate's job. A config may name a metric the client
    registers later, and failing at load time would be a false failure."""
    body = '- id: c\n  metric: nobody_registered_this\n  op: ">="\n  threshold: 0.5\n'
    assert load_checks(write(tmp_path, body))[0].metric == "nobody_registered_this"


def test_the_error_names_the_file_and_the_check(tmp_path: Path) -> None:
    body = "- id: broken\n  metric: recall@10\n"
    with pytest.raises(CheckError) as exc:
        load_checks(write(tmp_path, body, name="gates.yaml"))
    assert "gates.yaml" in str(exc.value)
    assert "broken" in str(exc.value)


def test_the_known_modes_are_exactly_what_the_spec_lists() -> None:
    assert set(OPS) == {"<=", ">=", "=="}
    assert VS_BASELINE_MODES == frozenset({"no_significant_regression"})


# ─── comparison ──────────────────────────────────────────────────────────────


def test_inequalities_are_exact() -> None:
    assert compare(">=", 0.6, 0.6) is True
    assert compare(">=", 0.5999999999, 0.6) is False
    assert compare("<=", 800.0, 800.0) is True
    assert compare("<=", 800.1, 800.0) is False


def test_equality_against_zero_tolerates_float_dust() -> None:
    """The case a pure relative tolerance cannot handle: isclose(x, 0.0) with
    only rel_tol never matches, because rel_tol scales by max(|a|, |b|) = 0."""
    assert compare("==", 0.0, 0.0) is True
    assert compare("==", 1e-17, 0.0) is True
    assert compare("==", 1e-13, 0.0) is True


def test_equality_against_zero_still_rejects_a_real_count() -> None:
    """A tolerance loose enough to swallow an actual error is not a gate."""
    assert compare("==", 1.0, 0.0) is False
    assert compare("==", 1e-9, 0.0) is False


def test_equality_tolerates_accumulated_float_error() -> None:
    assert compare("==", 0.1 + 0.2, 0.3) is True
    assert compare("==", 1.0 - 1e-15, 1.0) is True


def test_equality_still_rejects_a_genuinely_different_value() -> None:
    assert compare("==", 0.7378, 0.7377) is False
    assert compare("==", 0.99, 1.0) is False


def test_an_unknown_op_cannot_be_compared() -> None:
    with pytest.raises(CheckError, match="unknown op"):
        compare("!=", 1.0, 1.0)


def test_the_tolerance_is_not_configurable() -> None:
    """A per-check tolerance knob is a strictness dial, and a gate whose
    strictness is tunable per check is a gate someone quietly loosens."""
    import inspect

    params = list(inspect.signature(compare).parameters)
    assert params == ["op", "observed", "threshold"]
