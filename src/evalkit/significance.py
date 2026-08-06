"""Paired bootstrap: is a measured difference real, or is it sampling noise?

The problem this solves. W5 measured plain-vs-reasons at 3.5 points on n=100
and could not say whether that was a genuine effect. An aggregate difference
alone cannot answer it: with 100 queries, a 3.5-point gap is entirely
consistent both with "this change helps" and with "we happened to draw 100
queries that flatter it".

The method. You have one sample of 100 queries, but you want to know what
would happen across the many samples of 100 you did not draw. The bootstrap
manufactures those: resample your 100 queries *with replacement* 10,000 times,
and each resample is a plausible alternative universe in which the eval drew a
slightly different query set. Compute the metric difference in each, and the
spread of those 10,000 differences estimates how much the difference moves
around from sample to sample. If 95% of that spread sits above zero, the
effect survives the resampling; if the interval straddles zero, a different
sample of queries could plausibly have reversed the verdict.

Why paired. Resample *query ids*, then look up both systems' scores for those
same ids. Both systems faced identical queries, and query difficulty dominates
the variance — some claims are simply harder to retrieve for. Comparing
independently drawn samples throws that shared structure away and inflates the
apparent noise, which is why an unpaired test needs far more data to detect
the same real effect. Pairing subtracts the per-query difficulty out before
the statistics ever see it.

Two numbers come out, answering slightly different questions:

  - The 95% CI is the range of differences consistent with the data.
  - The p-value is computed against the null hypothesis by *centering* the
    per-query differences at zero, which simulates a world where the two
    systems are truly equivalent, and asking how often that world produces a
    difference as extreme as the one observed.
"""

from dataclasses import dataclass

import numpy as np

from evalkit.runner import RunResult

CONFIDENCE = 0.95


@dataclass(frozen=True)
class BootstrapResult:
    metric: str
    name_a: str
    name_b: str
    n_queries: int
    n_resamples: int
    observed: float  # mean(a) - mean(b), positive means a is ahead
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def significant(self) -> bool:
        """True when the 95% interval excludes zero — a defensible difference."""
        return self.ci_low > 0.0 or self.ci_high < 0.0


def _aligned_differences(a: RunResult, b: RunResult, metric: str) -> np.ndarray:
    """Per-query a-minus-b, aligned by query id rather than by position."""
    if not a.per_query or not b.per_query:
        raise ValueError("Cannot compare empty runs; both need per-query results")

    ids_a = [q.query_id for q in a.per_query]
    by_b = {q.query_id: q for q in b.per_query}

    only_a = [i for i in ids_a if i not in by_b]
    only_b = [i for i in by_b if i not in set(ids_a)]
    if only_a or only_b:
        raise ValueError(
            f"Runs cover different queries and cannot be paired: "
            f"only in {a.name!r}: {sorted(only_a)[:5]}, "
            f"only in {b.name!r}: {sorted(only_b)[:5]}"
        )

    for run_result in (a, b):
        available = run_result.per_query[0].metrics
        if metric not in available:
            raise KeyError(
                f"{metric!r} was not computed for run {run_result.name!r}; "
                f"available: {sorted(available)}"
            )

    return np.array(
        [q.metrics[metric] - by_b[q.query_id].metrics[metric] for q in a.per_query],
        dtype=float,
    )


def paired_bootstrap(
    a: RunResult,
    b: RunResult,
    metric: str,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> BootstrapResult:
    """Returns observed difference, 95% CI, and p-value."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")

    diffs = _aligned_differences(a, b, metric)
    n = len(diffs)
    observed = float(diffs.mean())

    # Each row is one resample: n query positions drawn with replacement.
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    resampled = diffs[idx].mean(axis=1)

    tail = (1.0 - CONFIDENCE) / 2.0
    ci_low, ci_high = np.percentile(resampled, [100 * tail, 100 * (1 - tail)])

    # Null hypothesis: the systems are equivalent. Shifting the resampled
    # means down by the observed difference centres them on zero, which is
    # exactly the distribution we would see if there were no real effect.
    # (resampled - observed) equals resampling the centred differences, so
    # this needs no second pass.
    null = resampled - observed
    extreme = int(np.count_nonzero(np.abs(null) >= abs(observed)))

    # The +1 is the standard correction: having never observed something in
    # 10,000 draws is evidence that it is rare, not that it is impossible, so
    # p is floored at 1/(n_resamples+1) rather than reported as exactly zero.
    p_value = (extreme + 1) / (n_resamples + 1)

    return BootstrapResult(
        metric=metric,
        name_a=a.name,
        name_b=b.name,
        n_queries=n,
        n_resamples=n_resamples,
        observed=observed,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=p_value,
    )
