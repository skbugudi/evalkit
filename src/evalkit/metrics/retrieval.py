"""Retrieval metrics as per-case metrics on the target path.

`core.recall_at_k` / `core.ndcg_at_k` take `(retrieved, relevant, k)`. The
registry's per-case protocol is `(TargetResponse, GoldenCase) -> float`. This
module adapts one to the other without touching either.

Names carry their k, because a check refers to a metric by a single string:
`recall@10`, `ndcg@10`. The registry is exact-name, so each k is its own entry.
`register_retrieval_metric` exists so a client can add `recall@50` without
editing this package.
"""

from __future__ import annotations

from evalkit.goldens import GoldenCase
from evalkit.metrics.core import ndcg_at_k, recall_at_k
from evalkit.registry import CaseMetricFn, register_metric
from evalkit.targets import TargetResponse

# Registered by default. Mirrors runner.DEFAULT_METRICS so the two paths report
# the same set out of the box.
DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10, 20)

RankMetricFn = "type: (list[str], set[str], int) -> float"


def _adapt(fn: object, k: int) -> CaseMetricFn:
    """Wrap a (retrieved, relevant, k) function as a per-case metric."""

    def metric(response: TargetResponse, case: GoldenCase) -> float:
        # Both accessors raise rather than returning a zero: scoring recall
        # against free text, or against a golden with no relevant ids, is a
        # configuration error and must not look like a bad system.
        return fn(response.ranked_ids, case.relevant, k)  # type: ignore[operator, no-any-return]

    return metric


def register_retrieval_metric(
    base: str, fn: object, k: int, *, higher_is_better: bool
) -> str:
    """Register `base@k` as a per-case metric. Returns the registered name.

    No default here either, tempting as one is: `(retrieved, relevant, k)` also
    describes "rank of the first relevant result", which is lower-is-better and
    would gate backwards under an assumed True.
    """
    name = f"{base}@{k}"
    register_metric(name, higher_is_better=higher_is_better)(_adapt(fn, k))
    return name


for _k in DEFAULT_KS:
    register_retrieval_metric("recall", recall_at_k, _k, higher_is_better=True)
register_retrieval_metric("ndcg", ndcg_at_k, 10, higher_is_better=True)

__all__ = ["DEFAULT_KS", "register_retrieval_metric"]
