"""Targets. Every HTTP test runs offline via httpx.MockTransport."""

from __future__ import annotations

from typing import Any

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


def mock_client(handler: Any) -> httpx.Client:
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
        CallableTarget(lambda case: [1, 2], name="local").invoke(CASE)  # type: ignore[list-item]


def test_callable_target_requires_a_name() -> None:
    with pytest.raises(TargetError, match="non-empty name"):
        CallableTarget(lambda case: [], name="")


# ─── HttpTarget ──────────────────────────────────────────────────────────────


def build(case: GoldenCase) -> dict[str, Any]:
    return {"query": case.query, "suburb": case.context.get("suburb")}


def extract(body: dict[str, Any]) -> list[str]:
    return [v["id"] for v in body["results"]]


def test_http_target_posts_payload_and_extracts_output() -> None:
    seen: list[dict[str, Any]] = []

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

    with pytest.raises(TargetError, match=r"failed after 2 attempt\(s\)"):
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
            lambda b: 42,  # type: ignore[arg-type,return-value]
            client=mock_client(handler),
        ).invoke(CASE)


def test_http_target_satisfies_the_protocol() -> None:
    assert isinstance(HttpTarget("http://x", "svc", build, extract), Target)


# ─── fixes from code review ──────────────────────────────────────────────────


def test_non_dict_json_body_raises_rather_than_corrupting_raw() -> None:
    """A JSON array would land in `raw` (declared dict) and turn the meta
    membership test into a value lookup, throwing a bare TypeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["a", "b"])

    with pytest.raises(TargetError, match="returned a JSON list, expected an object"):
        HttpTarget(
            "http://x/api", "svc", build, lambda b: [], client=mock_client(handler)
        ).invoke(CASE)


def test_json_array_containing_a_meta_key_no_longer_throws_typeerror() -> None:
    """Regression: `"cost_usd" in ["cost_usd"]` is True, then body["cost_usd"]
    raised TypeError straight out of invoke(), escaping the TargetError contract."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["cost_usd"])

    with pytest.raises(TargetError):
        HttpTarget(
            "http://x/api", "svc", build, lambda b: [], client=mock_client(handler)
        ).invoke(CASE)


def test_build_payload_failure_names_the_case() -> None:
    """Symmetry with extract(): a bare KeyError over a 500-case run tells you
    nothing about which case broke."""

    def bad_build(case: GoldenCase) -> dict[str, Any]:
        raise KeyError("missing ctx")

    with pytest.raises(TargetError, match=r"case 'q1': build_payload\(\) raised"):
        HttpTarget("http://x/api", "svc", bad_build, extract).invoke(CASE)


def test_a_single_client_is_reused_across_cases() -> None:
    """A client per case pays a TCP+TLS handshake each time, and since latency
    is measured around the call that cost lands inside latency_ms."""
    target = HttpTarget("http://x/api", "svc", build, extract)
    first = target._http
    second = target._http
    assert first is second
    target.close()


def test_close_is_a_noop_for_an_injected_client() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    client = mock_client(handler)
    target = HttpTarget("http://x/api", "svc", build, extract, client=client)
    target.close()
    assert target.invoke(CASE).output == []


def test_context_manager_closes_the_owned_client() -> None:
    with HttpTarget("http://x/api", "svc", build, extract) as target:
        _ = target._http
    assert target._owned_client is None


def test_meta_keys_are_configurable_without_editing_evalkit() -> None:
    """Acceptance criterion 4: a client lifts its own field without a fork."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [], "arvo_specific": 7})

    response = HttpTarget(
        "http://x/api",
        "svc",
        build,
        extract,
        client=mock_client(handler),
        meta_keys=("arvo_specific",),
    ).invoke(CASE)
    assert response.meta == {"arvo_specific": 7}


def test_error_message_reports_the_true_attempt_count() -> None:
    """5xx then 4xx WAS retried; the old message claimed it wasn't."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503 if calls["n"] == 1 else 400, json={})

    with pytest.raises(TargetError, match=r"HTTP 400 after 2 attempt\(s\)"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)
    assert calls["n"] == 2


def test_a_non_transport_http_error_surfaces_as_target_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TooManyRedirects("loop")

    with pytest.raises(TargetError, match="HTTP client error"):
        HttpTarget(
            "http://x/api", "svc", build, extract, client=mock_client(handler)
        ).invoke(CASE)


def test_empty_ranked_list_is_a_legitimate_result_not_an_error() -> None:
    """Zero recall is a score, not a failure."""
    assert CallableTarget(lambda case: [], name="local").invoke(CASE).output == []
