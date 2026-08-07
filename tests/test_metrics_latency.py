"""Latency percentiles.

The test that earns its keep is `test_p95_of_twenty_is_not_the_maximum`. The
common hand-written form — `sorted[floor(n * p / 100)]` — returns the maximum
whenever `n * p / 100` is an integer, which at p95 is every n divisible by 20.
Twenty cases is a completely ordinary eval size.
"""

from __future__ import annotations

import pytest

from evalkit.metrics.latency import (
    latency_mean,
    latency_p50,
    latency_p95,
    latency_p99,
    percentile,
)
from evalkit.registry import registered
from evalkit.results import CaseResult
from evalkit.targets import TargetResponse


def rows(latencies: list[float]) -> list[CaseResult]:
    return [
        CaseResult.from_response(
            f"q{i}", TargetResponse(output=["d1"], latency_ms=ms), {}
        )
        for i, ms in enumerate(latencies)
    ]


def test_all_four_aggregates_are_registered() -> None:
    names = registered()["aggregates"]
    for name in ("latency_p50", "latency_p95", "latency_p99", "latency_mean"):
        assert name in names


# ─── nearest-rank ────────────────────────────────────────────────────────────


def test_p95_of_twenty_is_not_the_maximum() -> None:
    """The bug this module exists to avoid: floor(20 * 0.95) = 19 indexes the
    20th and last element, so a 20-case run reports its worst case as p95."""
    values = [float(v) for v in range(1, 21)]  # 1..20 ascending
    assert percentile(values, 95) == 19.0
    assert percentile(values, 95) != max(values)


def test_p50_takes_the_upper_of_two_middles() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0


def test_p99_of_a_hundred() -> None:
    assert percentile([float(v) for v in range(1, 101)], 99) == 99.0


def test_p100_is_the_maximum_and_p0_the_minimum() -> None:
    values = [1.0, 5.0, 9.0]
    assert percentile(values, 100) == 9.0
    assert percentile(values, 0) == 1.0


def test_a_single_sample_is_every_percentile() -> None:
    for p in (0, 50, 95, 100):
        assert percentile([7.0], p) == 7.0


def test_no_samples_is_zero_not_a_crash() -> None:
    assert percentile([], 95) == 0.0


def test_a_percentile_outside_zero_to_a_hundred_raises() -> None:
    """0.95 instead of 95 is the classic slip; silently returning the minimum
    would report a latency gate as comfortably passing."""
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        percentile([1.0, 2.0], 195)
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], -1)


# ─── the aggregates ──────────────────────────────────────────────────────────


def test_the_aggregates_sort_before_taking_a_percentile() -> None:
    """Rows arrive in query order, not latency order."""
    unsorted = rows([500.0, 10.0, 900.0, 20.0])
    assert latency_p50(unsorted) == 20.0
    assert latency_p95(unsorted) == 900.0


def test_latency_mean() -> None:
    assert latency_mean(rows([10.0, 20.0, 60.0])) == 30.0


def test_an_empty_run_reports_zero_rather_than_dividing_by_it() -> None:
    assert latency_mean([]) == 0.0
    assert latency_p99([]) == 0.0
