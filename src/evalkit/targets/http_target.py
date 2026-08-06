"""Live-service target: POSTs a payload per case and extracts the output.

Retry policy: exactly one retry, on a 5xx or a transport failure (timeout,
connection error) only. A 4xx is a malformed request and retrying it just spends
money twice. Latency is measured around the whole attempt sequence including the
retry, because that is what a user would have waited.

One `httpx.Client` is reused for the life of the target. A client per case would
pay a fresh TCP+TLS handshake every time, and since latency is measured around
the call that handshake would land inside `latency_ms` — systematically
inflating the very percentiles this package exists to gate on.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any, Self

import httpx

from evalkit.goldens import GoldenCase
from evalkit.targets.base import TargetError, TargetResponse

BuildPayload = Callable[[GoldenCase], dict[str, Any]]
Extract = Callable[[dict[str, Any]], list[str] | str]

# Fields lifted into `meta` when the service exposes them. `raw` keeps
# everything regardless; this is only about what checks can reach conveniently.
# Override per target with `meta_keys=` — a client should never need to edit
# this package to surface its own field.
DEFAULT_META_KEYS: tuple[str, ...] = (
    "cost_usd",
    "cache_hit",
    "cached",
    "model",
    "tier",
    "trace_id",
)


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
        meta_keys: Sequence[str] = DEFAULT_META_KEYS,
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
        self._meta_keys = tuple(meta_keys)
        # An injected client is how tests drive this offline, via
        # httpx.MockTransport — no network, no extra dependency. When none is
        # injected we own one and reuse it across cases.
        self._injected_client = client
        self._owned_client: httpx.Client | None = None

    @property
    def _http(self) -> httpx.Client:
        if self._injected_client is not None:
            return self._injected_client
        if self._owned_client is None:
            self._owned_client = httpx.Client(timeout=self._timeout_s)
        return self._owned_client

    def close(self) -> None:
        """Release the connection pool. No-op when a client was injected."""
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def invoke(self, case: GoldenCase) -> TargetResponse:
        # Wrapped for the same reason extract() is: over a 500-case run a bare
        # KeyError with no case id tells you nothing about which case broke.
        try:
            payload = self._build_payload(case)
        except Exception as exc:
            raise TargetError(
                f"{self.name}: case {case.id!r}: build_payload() raised {exc!r}"
            ) from exc

        started = time.perf_counter()
        response: httpx.Response | None = None
        last_error: Exception | None = None
        attempts = 0

        for attempt in (1, 2):
            attempts = attempt
            try:
                response = self._http.post(
                    self.url,
                    json=payload,
                    headers=self._headers,
                    timeout=self._timeout_s,
                )
            except httpx.TransportError as exc:
                # TimeoutException subclasses TransportError, so this covers
                # both the spec's "timeout" and connection-level failures.
                last_error = exc
                response = None
                if attempt == 2:
                    break
                continue
            except httpx.HTTPError as exc:
                # e.g. TooManyRedirects — not retryable, but must still surface
                # as a TargetError so callers have one exception type to catch.
                raise TargetError(
                    f"{self.name}: case {case.id!r}: HTTP client error {exc!r}"
                ) from exc

            if response.status_code >= 500 and attempt == 1:
                last_error = TargetError(f"HTTP {response.status_code}")
                continue
            break

        latency_ms = (time.perf_counter() - started) * 1000

        if response is None:
            raise TargetError(
                f"{self.name}: case {case.id!r} failed after {attempts} attempt(s) — {last_error!r}"
            ) from last_error
        if response.status_code >= 400:
            raise TargetError(
                f"{self.name}: case {case.id!r} returned HTTP {response.status_code} "
                f"after {attempts} attempt(s)"
            )

        try:
            body: Any = response.json()
        except ValueError as exc:
            raise TargetError(
                f"{self.name}: case {case.id!r} returned non-JSON body"
            ) from exc

        # response.json() is typed Any, so without this a JSON array would flow
        # into `raw` (declared dict) and turn `k in body` into a value-membership
        # test — producing a bare TypeError out of invoke().
        if not isinstance(body, dict):
            raise TargetError(
                f"{self.name}: case {case.id!r} returned a JSON "
                f"{type(body).__name__}, expected an object"
            )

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

        meta = {k: body[k] for k in self._meta_keys if k in body}
        return TargetResponse(output=output, latency_ms=latency_ms, raw=body, meta=meta)

    def __repr__(self) -> str:
        return f"<HttpTarget {self.name!r} {self.url}>"


__all__ = ["DEFAULT_META_KEYS", "BuildPayload", "Extract", "HttpTarget"]
