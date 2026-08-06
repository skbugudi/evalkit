"""CaseResult — the row type that makes response/id mis-pairing unrepresentable."""

from __future__ import annotations

import pytest

from evalkit import CaseResult, QueryResult, RunResult, paired_bootstrap
from evalkit.targets import TargetResponse

RESP = TargetResponse(output=["v1", "v2"], latency_ms=12.5, meta={"cost_usd": 0.001})


def test_the_response_travels_with_the_id() -> None:
    """The whole point: one sequence, no index alignment to get wrong."""
    row = CaseResult.from_response("q1", RESP, {"recall@1": 1.0})
    assert row.query_id == "q1"
    assert row.response is RESP
    assert row.response.latency_ms == 12.5


def test_retrieved_is_projected_from_the_response() -> None:
    """Two fields, one source of truth — from_response keeps them consistent."""
    row = CaseResult.from_response("q1", RESP, {})
    assert row.retrieved == ["v1", "v2"]


def test_a_text_response_projects_to_no_ranked_ids() -> None:
    text = TargetResponse(output="an answer", latency_ms=1.0)
    row = CaseResult.from_response("q1", text, {})
    assert row.retrieved == []
    assert row.response.text == "an answer"


def test_response_is_required_not_optional() -> None:
    """Optional would force a None branch in every aggregate — the silent-zero
    shape principle 3 forbids."""
    with pytest.raises(TypeError):
        CaseResult(query_id="q1", retrieved=[], metrics={})  # type: ignore[call-arg]


# ─── compatibility with the frozen retrieval path ────────────────────────────


def test_a_case_result_is_a_query_result() -> None:
    assert isinstance(CaseResult.from_response("q1", RESP, {}), QueryResult)


def test_paired_bootstrap_consumes_runs_made_of_case_results() -> None:
    """significance.py is frozen and reads .query_id / .metrics — both inherited,
    so the new row type flows through the existing statistics untouched."""
    ids = [f"q{i}" for i in range(30)]
    a = RunResult(
        name="a",
        per_query=[CaseResult.from_response(i, RESP, {"ndcg@10": 0.9}) for i in ids],
    )
    b = RunResult(
        name="b",
        per_query=[CaseResult.from_response(i, RESP, {"ndcg@10": 0.5}) for i in ids],
    )
    verdict = paired_bootstrap(a, b, "ndcg@10")
    assert verdict.observed == pytest.approx(0.4)
    assert verdict.significant


def test_mixed_rows_still_pair_by_id_not_position() -> None:
    """A run of CaseResults compared against a run of plain QueryResults, with
    b in reverse order: alignment must still be by id."""
    ids = [f"q{i}" for i in range(10)]
    a = RunResult(
        name="a", per_query=[CaseResult.from_response(i, RESP, {"m": 1.0}) for i in ids]
    )
    b = RunResult(
        name="b",
        per_query=[
            QueryResult(query_id=i, retrieved=[], metrics={"m": 1.0})
            for i in reversed(ids)
        ],
    )
    assert paired_bootstrap(a, b, "m").observed == 0.0
