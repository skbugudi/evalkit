import pytest

from evalkit.corpus import Query
from evalkit.runner import QueryResult, RunResult, run

QUERIES = [Query(id="q1", text="first"), Query(id="q2", text="second")]
QRELS = {"q1": {"a"}, "q2": {"b"}}

# q1: relevant doc at rank 1. q2: relevant doc at rank 2.
RANKINGS = {"q1": ["a", "x"], "q2": ["x", "b"]}


def fake_retriever(query: Query) -> list[str]:
    return RANKINGS[query.id]


# ─── per-query granularity — the point of the whole design ───────────────────


def test_keeps_one_result_per_query_in_order() -> None:
    result = run("fake", fake_retriever, QUERIES, QRELS, ["recall@1"])
    assert [r.query_id for r in result.per_query] == ["q1", "q2"]


def test_captures_the_retrieved_ranking() -> None:
    result = run("fake", fake_retriever, QUERIES, QRELS, ["recall@1"])
    assert result.per_query[0].retrieved == ["a", "x"]


def test_per_query_metrics_differ_between_queries() -> None:
    """Aggregates would hide this: q1 hits at rank 1, q2 does not."""
    result = run("fake", fake_retriever, QUERIES, QRELS, ["recall@1"])
    assert result.per_query[0].metrics["recall@1"] == 1.0
    assert result.per_query[1].metrics["recall@1"] == 0.0


def test_run_records_its_name() -> None:
    assert run("bm25", fake_retriever, QUERIES, QRELS, ["recall@1"]).name == "bm25"


# ─── metric specs ────────────────────────────────────────────────────────────


def test_computes_every_requested_metric() -> None:
    result = run(
        "fake", fake_retriever, QUERIES, QRELS, ["recall@1", "recall@2", "ndcg@10"]
    )
    assert set(result.per_query[0].metrics) == {"recall@1", "recall@2", "ndcg@10"}


def test_k_is_parsed_from_the_spec() -> None:
    # q2's hit is at rank 2: invisible at k=1, found at k=2.
    result = run("fake", fake_retriever, QUERIES, QRELS, ["recall@1", "recall@2"])
    assert result.per_query[1].metrics["recall@1"] == 0.0
    assert result.per_query[1].metrics["recall@2"] == 1.0


def test_unknown_metric_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="bogus"):
        run("fake", fake_retriever, QUERIES, QRELS, ["bogus@5"])


def test_malformed_metric_spec_is_rejected() -> None:
    with pytest.raises(ValueError, match="recall"):
        run("fake", fake_retriever, QUERIES, QRELS, ["recall"])


# ─── aggregation ─────────────────────────────────────────────────────────────


def test_mean_averages_across_queries() -> None:
    result = run("fake", fake_retriever, QUERIES, QRELS, ["recall@1"])
    assert result.mean("recall@1") == 0.5


def test_mean_rejects_a_metric_that_was_not_computed() -> None:
    result = run("fake", fake_retriever, QUERIES, QRELS, ["recall@1"])
    with pytest.raises(KeyError, match="ndcg@10"):
        result.mean("ndcg@10")


def test_mean_of_an_empty_run_is_an_error_not_a_crash() -> None:
    empty = RunResult(name="nothing", per_query=[])
    with pytest.raises(ValueError, match="empty"):
        empty.mean("recall@1")


# ─── unjudged queries must fail loudly, not score zero ───────────────────────


def test_query_without_judgments_is_rejected() -> None:
    """Scoring an unjudged query as 0.0 would silently drag the mean down."""
    queries = [*QUERIES, Query(id="q3", text="unjudged")]
    with pytest.raises(ValueError, match="q3"):
        run("fake", fake_retriever, queries, QRELS, ["recall@1"])


# ─── paired comparison — what per-query granularity buys you ─────────────────


def test_results_support_paired_comparison() -> None:
    """Two systems, same queries: per-query lets you see who wins where."""
    a = run("a", fake_retriever, QUERIES, QRELS, ["recall@1"])
    b = run("b", lambda q: list(reversed(RANKINGS[q.id])), QUERIES, QRELS, ["recall@1"])

    pairs = [
        (x.metrics["recall@1"], y.metrics["recall@1"])
        for x, y in zip(a.per_query, b.per_query, strict=True)
    ]
    assert pairs == [(1.0, 0.0), (0.0, 1.0)]
    # Identical means, opposite per-query behaviour — the case aggregates hide.
    assert a.mean("recall@1") == b.mean("recall@1")


def test_query_result_is_constructible_directly() -> None:
    qr = QueryResult(query_id="q1", retrieved=["a"], metrics={"recall@1": 1.0})
    assert qr.metrics["recall@1"] == 1.0
