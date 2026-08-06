"""Live-service target: POSTs a payload per case and extracts the output.

Retry policy: exactly one retry, on a 5xx or a timeout only. A 4xx is a
malformed request and retrying it just spends money twice. Latency is measured
around the whole attempt sequence including the retry, because that is what a
user would have waited.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from evalkit.goldens import GoldenCase
from evalkit.targets.base import TargetError, TargetResponse

BuildPayload = Callable[[GoldenCase], dict[str, Any]]
Extract = Callable[[dict[str, Any]], list[str] | str]

# Fields lifted into `meta` when the service exposes them. `raw` keeps
# everything regardless; this is only about what checks can reach conveniently.
_META_KEYS = ("cost_usd", "cache_hit", "cached", "model", "tier", "trace_id")


class HttpTarget:
    """Evaluate a live HTTP endpoint."""

    def __init__(
        self,
        url: str,
        name: str,
        build_payload: BuildPayload,
        extract: Extract,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not url:
            raise TargetError("HttpTarget requires a url")
        if not name:
            raise TargetError("HttpTarget requires a non-empty name")
        self.url = url
        self.name = name
        self._build_payload = build_payload
        self._extract = extract
        self._headers = dict(headers or {})
        self._timeout_s = timeout_s
        # An injected client is how tests drive this offline, via
        # httpx.MockTransport — no network, no extra dependency.
        self._client = client

    def _post_once(self, payload: dict[str, Any]) -> httpx.Response:
        if self._client is not None:
            return self._client.post(
                self.url, json=payload, headers=self._headers, timeout=self._timeout_s
            )
        with httpx.Client(timeout=self._timeout_s) as client:
            return client.post(self.url, json=payload, headers=self._headers)

    def invoke(self, case: GoldenCase) -> TargetResponse:
        payload = self._build_payload(case)
        started = time.perf_counter()

        response: httpx.Response | None = None
        last_error: Exception | None = None
        for attempt in (1, 2):
            try:
                response = self._post_once(payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                response = None
                if attempt == 2:
                    break
                continue

            if response.status_code >= 500 and attempt == 1:
                last_error = TargetError(f"HTTP {response.status_code}")
                continue
            break

        latency_ms = (time.perf_counter() - started) * 1000

        if response is None:
            raise TargetError(
                f"{self.name}: case {case.id!r} failed after retry — {last_error!r}"
            ) from last_error
        if response.status_code >= 400:
            raise TargetError(
                f"{self.name}: case {case.id!r} returned HTTP {response.status_code} "
                f"({'retried once' if response.status_code >= 500 else 'not retried; 4xx is a bad request'})"
            )

        try:
            body: dict[str, Any] = response.json()
        except ValueError as exc:
            raise TargetError(
                f"{self.name}: case {case.id!r} returned non-JSON body"
            ) from exc

        try:
            output = self._extract(body)
        except Exception as exc:
            raise TargetError(
                f"{self.name}: case {case.id!r}: extract() raised {exc!r}"
            ) from exc

        if not isinstance(output, (list, str)):
            raise TargetError(
                f"{self.name}: case {case.id!r}: extract() returned "
                f"{type(output).__name__}; expected a list of ids or a string"
            )

        meta = {k: body[k] for k in _META_KEYS if k in body}
        return TargetResponse(output=output, latency_ms=latency_ms, raw=body, meta=meta)

    def __repr__(self) -> str:
        return f"<HttpTarget {self.name!r} {self.url}>"


__all__ = ["BuildPayload", "Extract", "HttpTarget"]
