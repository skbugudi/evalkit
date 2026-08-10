"""Retrieval metrics on the target path.

`core.recall_at_k` is already covered by the frozen `test_metrics.py`. What is
new here is the *adapter*: `(TargetResponse, GoldenCase) -> float`. So these
tests pin the adaptation and the failure modes, not the arithmetic.
"""

from __future__ import annotations

import pytest

from evalkit.goldens import GoldenCase, GoldenError
from evalkit.metrics.retrieval import DEFAULT_KS, register_retrieval_metric
from evalkit.registry import RegistryError, get_metric, registered
from evalkit.targets import TargetError, TargetResponse


def case(**kw: object) -> GoldenCase:
    base: dict[str, object] = {"id": "q1", "query": "a query", "expected": {"d1", "d2"}}
    base.update(kw)
    return GoldenCase(**base)  # type: ignore[arg-type]


def response(ids: list[str]) -> TargetResponse:
    return TargetResponse(output=ids, latency_ms=1.0)


def test_every_default_k_is_registered() -> None:
    names = registered()["metrics"]
    for k in DEFAULT_KS:
        assert f"recall@{k}" in names
    assert "ndcg@10" in names


def test_recall_at_k_scores_a_response_against_a_case() -> None:
    metric = get_metric("recall@3")
    assert metric(response(["d1", "x", "d2"]), case()) == 1.0
    assert metric(response(["d1", "x", "y"]), case()) == 0.5
    assert metric(response(["x", "y", "z"]), case()) == 0.0


def test_k_actually_truncates() -> None:
    """recall@1 and recall@3 must disagree on the same response, or the k in the
    registered name is decoration."""
    r = response(["x", "d1", "d2"])
    assert get_metric("recall@1")(r, case()) == 0.0
    assert get_metric("recall@3")(r, case()) == 1.0


def test_ndcg_rewards_rank() -> None:
    early = get_metric("ndcg@10")(response(["d1", "d2", "x"]), case())
    late = get_metric("ndcg@10")(response(["x", "d1", "d2"]), case())
    assert early > late


def test_a_text_response_raises_rather_than_scoring_zero() -> None:
    """Scoring recall against free text is a configuration error. A zero here
    would be indistinguishable from a system that retrieved nothing right."""
    text = TargetResponse(output="an answer in prose", latency_ms=1.0)
    with pytest.raises(TargetError, match="ranked list"):
        get_metric("recall@10")(text, case())


def test_a_text_golden_raises_rather_than_scoring_zero() -> None:
    with pytest.raises(GoldenError, match="relevant ids"):
        get_metric("recall@10")(response(["d1"]), case(expected="the answer"))


def test_a_case_with_no_expected_raises() -> None:
    with pytest.raises(GoldenError):
        get_metric("recall@10")(response(["d1"]), case(expected=None))


# ─── the extension point ─────────────────────────────────────────────────────


def test_a_client_can_add_a_k_without_editing_the_package() -> None:
    from evalkit.metrics.core import recall_at_k

    name = register_retrieval_metric("recall", recall_at_k, 4, higher_is_better=True)
    assert name == "recall@4"
    assert get_metric(name)(response(["x", "y", "d1", "d2"]), case()) == 1.0


def test_registering_the_same_k_twice_raises() -> None:
    from evalkit.metrics.core import recall_at_k

    with pytest.raises(RegistryError, match="already registered"):
        register_retrieval_metric("recall", recall_at_k, 10, higher_is_better=True)
