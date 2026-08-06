"""Ground-truth tests for the paired bootstrap.

The strategy: construct systems whose answer we already know, and check the
statistics agree. A significance test that cannot recognise a system that wins
on every single query, or that claims a difference between a system and itself,
is worse than useless — it launders noise into confidence.
"""

import pytest

from evalkit.runner import QueryResult, RunResult
from evalkit.significance import paired_bootstrap

METRIC = "ndcg@10"


def make_run(name: str, scores: dict[str, float], metric: str = METRIC) -> RunResult:
    return RunResult(
        name=name,
        per_query=[
            QueryResult(query_id=qid, retrieved=[], metrics={metric: s})
            for qid, s in scores.items()
        ],
    )


IDS = [f"q{i}" for i in range(50)]


# ─── ground truth 1: one system better on every query ────────────────────────


def test_uniformly_better_system_excludes_zero() -> None:
    a = make_run("a", {q: 0.8 for q in IDS})
    b = make_run("b", {q: 0.5 for q in IDS})
    result = paired_bootstrap(a, b, METRIC)

    assert result.observed == pytest.approx(0.3)
    assert result.ci_low > 0, "a wins every query; the CI cannot include zero"
    assert result.significant


def test_better_by_a_varying_margin_still_excludes_zero() -> None:
    """A constant gap is degenerate (zero variance). This one has spread."""
    a = make_run("a", {q: 0.5 + 0.01 * (i % 7) + 0.2 for i, q in enumerate(IDS)})
    b = make_run("b", {q: 0.5 + 0.01 * (i % 7) for i, q in enumerate(IDS)})
    result = paired_bootstrap(a, b, METRIC)

    assert result.observed == pytest.approx(0.2)
    assert result.ci_low > 0
    assert result.p_value < 0.05


def test_uniformly_worse_system_is_also_detected() -> None:
    a = make_run("a", {q: 0.2 for q in IDS})
    b = make_run("b", {q: 0.6 for q in IDS})
    result = paired_bootstrap(a, b, METRIC)

    assert result.observed == pytest.approx(-0.4)
    assert result.ci_high < 0
    assert result.significant


# ─── ground truth 2: a system compared with itself ───────────────────────────


def test_identical_systems_contain_zero() -> None:
    scores = {q: 0.1 * (i % 9) for i, q in enumerate(IDS)}
    a, b = make_run("a", scores), make_run("b", dict(scores))
    result = paired_bootstrap(a, b, METRIC)

    assert result.observed == 0.0
    assert result.ci_low <= 0 <= result.ci_high
    assert not result.significant


def test_identical_systems_have_p_value_of_one() -> None:
    scores = {q: 0.1 * (i % 9) for i, q in enumerate(IDS)}
    result = paired_bootstrap(
        make_run("a", scores), make_run("b", dict(scores)), METRIC
    )
    assert result.p_value == pytest.approx(1.0)


# ─── the interesting case: a real-looking gap that is not significant ────────


def test_a_small_noisy_edge_straddles_zero() -> None:
    """Mirrors hybrid-vs-dense: mostly ties, wins and losses nearly balanced."""
    a_scores, b_scores = {}, {}
    for i, q in enumerate(IDS):
        if i < 7:
            a_scores[q], b_scores[q] = 0.9, 0.4  # a wins
        elif i < 13:
            a_scores[q], b_scores[q] = 0.4, 0.9  # b wins
        else:
            a_scores[q] = b_scores[q] = 0.6  # tie
    result = paired_bootstrap(make_run("a", a_scores), make_run("b", b_scores), METRIC)

    assert result.observed > 0, "a is ahead on the aggregate"
    assert result.ci_low < 0 < result.ci_high, "but the CI must straddle zero"
    assert not result.significant
    assert result.p_value > 0.05


# ─── paired means paired: alignment is by query id, never by position ────────


def test_pairs_by_query_id_not_by_position() -> None:
    a_scores = {q: 0.1 * (i % 9) for i, q in enumerate(IDS)}
    b_scores = {q: 0.05 * (i % 5) for i, q in enumerate(IDS)}

    ordered = paired_bootstrap(make_run("a", a_scores), make_run("b", b_scores), METRIC)
    shuffled_b = dict(reversed(list(b_scores.items())))
    reordered = paired_bootstrap(
        make_run("a", a_scores), make_run("b", shuffled_b), METRIC
    )

    assert ordered.observed == pytest.approx(reordered.observed)
    assert ordered.ci_low == pytest.approx(reordered.ci_low)
    assert ordered.ci_high == pytest.approx(reordered.ci_high)


def test_mismatched_query_sets_are_rejected() -> None:
    a = make_run("a", {"q1": 1.0, "q2": 0.0})
    b = make_run("b", {"q1": 1.0, "q3": 0.0})
    with pytest.raises(ValueError, match="q2|q3"):
        paired_bootstrap(a, b, METRIC)


# ─── reproducibility and symmetry ────────────────────────────────────────────


def test_same_seed_gives_identical_results() -> None:
    a = make_run("a", {q: 0.1 * (i % 9) for i, q in enumerate(IDS)})
    b = make_run("b", {q: 0.05 * (i % 5) for i, q in enumerate(IDS)})
    first = paired_bootstrap(a, b, METRIC, seed=7)
    second = paired_bootstrap(a, b, METRIC, seed=7)
    assert (first.observed, first.ci_low, first.ci_high, first.p_value) == (
        second.observed,
        second.ci_low,
        second.ci_high,
        second.p_value,
    )


def test_swapping_the_systems_mirrors_the_interval() -> None:
    a = make_run("a", {q: 0.1 * (i % 9) + 0.2 for i, q in enumerate(IDS)})
    b = make_run("b", {q: 0.1 * (i % 9) for i, q in enumerate(IDS)})
    forward = paired_bootstrap(a, b, METRIC)
    backward = paired_bootstrap(b, a, METRIC)

    assert forward.observed == pytest.approx(-backward.observed)
    assert forward.ci_low == pytest.approx(-backward.ci_high)
    assert forward.p_value == pytest.approx(backward.p_value)


def test_p_value_stays_in_the_unit_interval() -> None:
    a = make_run("a", {q: 0.1 * (i % 9) for i, q in enumerate(IDS)})
    b = make_run("b", {q: 0.05 * (i % 5) for i, q in enumerate(IDS)})
    result = paired_bootstrap(a, b, METRIC)
    assert 0.0 <= result.p_value <= 1.0


def test_confidence_interval_brackets_the_observed_difference() -> None:
    a = make_run("a", {q: 0.1 * (i % 9) + 0.2 for i, q in enumerate(IDS)})
    b = make_run("b", {q: 0.1 * (i % 9) for i, q in enumerate(IDS)})
    result = paired_bootstrap(a, b, METRIC)
    assert result.ci_low <= result.observed <= result.ci_high


# ─── input validation ────────────────────────────────────────────────────────


def test_missing_metric_is_rejected() -> None:
    a = make_run("a", {q: 0.5 for q in IDS})
    b = make_run("b", {q: 0.5 for q in IDS})
    with pytest.raises(KeyError, match="recall@1"):
        paired_bootstrap(a, b, "recall@1")


def test_empty_runs_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap(RunResult("a", []), RunResult("b", []), METRIC)


def test_resample_count_must_be_positive() -> None:
    a = make_run("a", {q: 0.5 for q in IDS})
    b = make_run("b", {q: 0.4 for q in IDS})
    with pytest.raises(ValueError, match="n_resamples"):
        paired_bootstrap(a, b, METRIC, n_resamples=0)


def test_result_reports_its_provenance() -> None:
    a = make_run("a", {q: 0.5 for q in IDS})
    b = make_run("b", {q: 0.4 for q in IDS})
    result = paired_bootstrap(a, b, METRIC, n_resamples=500, seed=3)
    assert result.metric == METRIC
    assert (result.name_a, result.name_b) == ("a", "b")
    assert result.n_queries == len(IDS)
    assert result.n_resamples == 500
