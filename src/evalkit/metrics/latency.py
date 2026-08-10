"""Latency percentiles — whole-run aggregates.

Nearest-rank, deliberately NOT `sorted[floor(n * p / 100)]`. That expression
returns the **maximum** whenever `n * p / 100` lands on an integer — at p95 that
is every n divisible by 20. A 20-case run then reports p100 and calls it p95.
This is not hypothetical: it was live in seven of ten hand-written audit scripts
in the project this package was extracted from.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from evalkit.registry import register_aggregate
from evalkit.results import CaseResult


def percentile(sorted_values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile of an ascending-sorted sequence.

    Returns 0.0 for an empty input rather than raising: a percentile over no
    samples is reported by the check as a value, and every aggregate here is
    guarded by the run having at least one row.
    """
    if not sorted_values:
        return 0.0
    if not 0 <= p <= 100:
        raise ValueError(f"percentile must be in [0, 100], got {p}")
    rank = math.ceil(p / 100 * len(sorted_values))
    index = min(len(sorted_values) - 1, max(0, rank - 1))
    return sorted_values[index]


def _latencies(rows: Sequence[CaseResult]) -> list[float]:
    return sorted(row.response.latency_ms for row in rows)


@register_aggregate("latency_p50", higher_is_better=False)
def latency_p50(rows: Sequence[CaseResult]) -> float:
    return percentile(_latencies(rows), 50)


@register_aggregate("latency_p95", higher_is_better=False)
def latency_p95(rows: Sequence[CaseResult]) -> float:
    return percentile(_latencies(rows), 95)


@register_aggregate("latency_p99", higher_is_better=False)
def latency_p99(rows: Sequence[CaseResult]) -> float:
    return percentile(_latencies(rows), 99)


@register_aggregate("latency_mean", higher_is_better=False)
def latency_mean(rows: Sequence[CaseResult]) -> float:
    values = _latencies(rows)
    return sum(values) / len(values) if values else 0.0


__all__ = [
    "latency_mean",
    "latency_p50",
    "latency_p95",
    "latency_p99",
    "percentile",
]
