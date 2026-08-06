"""Targets. Every HTTP test runs offline via httpx.MockTransport."""

from __future__ import annotations

import httpx
import pytest

from evalkit.goldens import GoldenCase
from evalkit.targets import (
    CallableTarget,
    HttpTarget,
    Target,
    TargetError,
    TargetResponse,
)

CASE = GoldenCase(
    id="q1", query="cheap pasta", expected={"v1"}, context={"suburb": "Bondi"}
)


def mock_client(handler) -> httpx.Client:  # type: ignore[no-untyped-def]
    return httpx.Client(transport=httpx.MockTransport(handler))


# ─── TargetResponse ──────────────────────────────────────────────────────────


def test_ranked_ids_and_text_accessors() -> None:
    assert TargetResponse(output=["a"], latency_ms=1.0).ranked_ids == ["a"]
    assert TargetResponse(output="hi", latency_ms=1.0).text == "hi"


def test_accessors_raise_on_the_wrong_output_kind() -> None:
    """A retrieval metric against free text is a config error, not a zero."""
    with pytest.raises(TargetError, match="got text"):
        _ = TargetResponse(output="hi", latency_ms=1.0).ranked_ids
    with pytest.raises(TargetError, match="expected a text output"):
        _ = TargetResponse(output=["a"], latency_ms=1.0).text


# ─── CallableTarget ──────────────────────────────────────────────────────────


def test_callable_target_returns_output_and_measures_latency() -> None:
    target = CallableTarget(lambda case: [case.id, "v2"], name="local")
    response = target.invoke(CASE)
    assert response.output == ["q1", "v2"]
    assert response.latency_ms >= 0
    assert isinstance(target, Target)


def test_callable_target_propagates_failure_as_target_error() -> None:
    def boom(case: GoldenCase) -> list[str]:
        raise ValueError("kaboom")

    with pytest.raises(TargetError, match="case 'q1' raised"):
        CallableTarget(boom, name="local").invoke(CASE)


def test_callable_target_rejects_a_bad_return_type() -> None:
    with pytest.raises(TargetError, match="returned dict"):
        CallableTarget(lambda case: {"not": "valid"}, name="local").invoke(CASE)  # type: ignore[arg-type,return-value]


def test_callable_target_rejects_non_string_ids() -> None:
    with pytest.raises(TargetError, match="non-strings"):
        CallableTarget(lambda case: [1, 2], name="local").invoke(CASE)  # type: ignore[arg-type,return-value]


def test_callable_target_requires_a_name() -> None:
    with pytest.raises(TargetError, match="non-empty name"):
        CallableTarget(lambda case: [], name="")


# ─── HttpTarget ──────────────────────────────────────────────────────────────


def build(case: GoldenCase) -> dict[str, object]:
    return {"query": case.query, "suburb": case.context.get("suburb")}


def extract(body: dict[str, object]) -> list[str]:
    return [v["id"] for v in body["results"]]  # type: ignore[index,union-attr]


def test_http_target_posts_payload_and_extracts_output() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        seen.append(_json.loads(request.content))
        return httpx.Response(200, json={"results": [{"id": "v1"}, {"id": "v2"}]})

    target = HttpTarget(
        "http://x/api", "svc", build, extract, client=mock_client(handler)
    )
    response = target.invoke(CASE)

    assert response.output == ["v1", "v2"]
    assert seen == [{"query": "cheap pasta", "suburb": "Bondi"}]
    assert response.raw == {"results": [{"id": "v1"}, {"id": "v2"}]}


def test_http_target_sends_headers() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("x-api-key"))
        return httpx.Response(200, json={"results": []})

    HttpTarget(
        "http://x/api",
        "svc",
        build,
        extract,
        headers={"x-api-key": "k"},
        client=mock_client(handler),
    ).invoke(CASE)
    assert seen == ["k"]


def test_http_target_lifts_known_meta_fields() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [], "cost_usd": 0.002, "model": "x", "other": "ignored"},
        )

    response = HttpTarget(
        "http://x/api", "svc", build, extract, client=mock_client(handler)
    ).invoke(CASE)
    assert response.meta == {"cost_usd": 0.002, "model": "x"}
    assert "other" in response.raw  # raw keeps everything


def test_http_target_retries_once_on_5xx_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"results": [{"id": "v1"}]})

    response = HttpTarget(
        "http://x/api", "svc", build, extract, client=mock_client(handler)
    ).invoke(CASE)
    assert calls["n"] == 2
    assert response.output == ["v1"]


def test_http_target_gives_up_after_one_retry() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={})

    with pytest.raises(TargetError, match="HTTP 500"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)
    assert calls["n"] == 2


def test_http_target_does_not_retry_a_4xx() -> None:
    """A 400 is a bad request; retrying just spends the money twice."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={})

    with pytest.raises(TargetError, match="HTTP 400"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)
    assert calls["n"] == 1


def test_http_target_retries_once_on_timeout() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectTimeout("slow")

    with pytest.raises(TargetError, match="failed after retry"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)
    assert calls["n"] == 2


def test_latency_covers_the_retry() -> None:
    """A user waited for both attempts, so the measurement must include both."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        import time

        calls["n"] += 1
        time.sleep(0.01)
        if calls["n"] == 1:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"results": []})

    response = HttpTarget(
        "http://x/api", "svc", build, extract, client=mock_client(handler)
    ).invoke(CASE)
    assert response.latency_ms >= 20


def test_non_json_body_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>nope</html>")

    with pytest.raises(TargetError, match="non-JSON body"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)


def test_extract_failure_names_the_case() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    with pytest.raises(TargetError, match="case 'q1': extract\\(\\) raised"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)


def test_extract_returning_a_bad_type_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    with pytest.raises(TargetError, match="extract\\(\\) returned int"):
        HttpTarget(
            "http://x/api",
            "svc",
            build,
            lambda b: 42,
            client=mock_client(handler),  # type: ignore[arg-type,return-value]
        ).invoke(CASE)


def test_http_target_satisfies_the_protocol() -> None:
    assert isinstance(HttpTarget("http://x", "svc", build, extract), Target)
