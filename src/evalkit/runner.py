"""Evaluation harness: run a retriever over a golden set, keep per-query results.

The design decision is per-query granularity. An aggregate tells you a system
scores 0.7377; it cannot tell you *which* queries it won or lost, so it cannot
tell you whether system A genuinely beats system B or merely averages higher.
Two systems with identical means can disagree on every single query — see
test_results_support_paired_comparison.

Everything downstream (paired significance tests, win/loss analysis, error
triage, regression diffs) needs the per-query rows. Aggregates are derived
from them by `RunResult.mean`, never the other way round.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from evalkit.corpus import Query
from evalkit.metrics import ndcg_at_k, recall_at_k

# A retriever takes a Query and returns doc ids, best first. It receives the
# whole Query (not just the text) so implementations can key off `id` — the
# dense retriever, for instance, looks up a cached embedding by query index.
Retriever = Callable[[Query], list[str]]

# Metrics share one shape: (retrieved, relevant, k) -> score.
MetricFn = Callable[[list[str], set[str], int], float]

METRICS: dict[str, MetricFn] = {
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
}

DEFAULT_METRICS = (
    "recall@1",
    "recall@3",
    "recall@5",
    "recall@10",
    "recall@20",
    "ndcg@10",
)


@dataclass
class QueryResult:
    query_id: str
    retrieved: list[str]
    metrics: dict[str, float]  # {"recall@1": 1.0, "ndcg@10": 0.63}


@dataclass
class RunResult:
    name: str
    per_query: list[QueryResult]

    def mean(self, metric: str) -> float:
        """Average one metric across queries. Derived from per_query, always."""
        if not self.per_query:
            raise ValueError(f"Run {self.name!r} is empty; nothing to average")
        try:
            return fmean(q.metrics[metric] for q in self.per_query)
        except KeyError:
            raise KeyError(
                f"{metric!r} was not computed for run {self.name!r}; "
                f"available: {sorted(self.per_query[0].metrics)}"
            ) from None

    def __len__(self) -> int:
        return len(self.per_query)


def _parse_metric(spec: str) -> tuple[str, MetricFn, int]:
    """'recall@10' -> ('recall@10', recall_at_k, 10)."""
    name, sep, k_text = spec.partition("@")
    if not sep or not k_text.isdigit():
        raise ValueError(
            f"Malformed metric spec {spec!r}; expected 'name@k', e.g. 'recall@10'"
        )
    if name not in METRICS:
        raise ValueError(
            f"Unknown metric {name!r} in spec {spec!r}; known: {sorted(METRICS)}"
        )
    return spec, METRICS[name], int(k_text)


def run(
    name: str,
    retriever: Retriever,
    queries: Sequence[Query],
    qrels: dict[str, set[str]],
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> RunResult:
    """Evaluate `retriever` over `queries`, returning per-query results.

    Every query must have judgments in `qrels`. Scoring an unjudged query as
    0.0 would silently drag the mean down and look like a worse system rather
    than a broken evaluation, so this raises instead.
    """
    specs = [_parse_metric(s) for s in metrics]

    unjudged = [q.id for q in queries if q.id not in qrels]
    if unjudged:
        shown = ", ".join(unjudged[:5])
        more = f" (and {len(unjudged) - 5} more)" if len(unjudged) > 5 else ""
        raise ValueError(
            f"{len(unjudged)} quer(y/ies) have no judgments: {shown}{more}"
        )

    per_query = []
    for query in queries:
        retrieved = retriever(query)
        relevant = qrels[query.id]
        per_query.append(
            QueryResult(
                query_id=query.id,
                retrieved=retrieved,
                metrics={label: fn(retrieved, relevant, k) for label, fn, k in specs},
            )
        )
    return RunResult(name=name, per_query=per_query)
