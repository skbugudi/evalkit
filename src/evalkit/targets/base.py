"""The Target protocol and the response every target returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from evalkit.goldens import GoldenCase


class TargetError(RuntimeError):
    """Raised when a target cannot produce a response.

    Deliberately fatal rather than "score this case zero": an unreachable
    endpoint is a broken harness, and a broken harness that scores zero looks
    exactly like a system that got worse.
    """


@dataclass(frozen=True)
class TargetResponse:
    output: list[str] | str
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ranked_ids(self) -> list[str]:
        """`output` as a ranked id list, for retrieval metrics.

        Raises on a text output — scoring recall against free text is a
        configuration error, not a zero.
        """
        if isinstance(self.output, list):
            return self.output
        raise TargetError(
            "expected a ranked list of ids for a retrieval metric, got text. "
            "Check the target's `extract` function or the metric choice."
        )

    @property
    def text(self) -> str:
        """`output` as text, for judge and text metrics."""
        if isinstance(self.output, str):
            return self.output
        raise TargetError("expected a text output, got a ranked list of ids")


@runtime_checkable
class Target(Protocol):
    name: str

    def invoke(self, case: GoldenCase) -> TargetResponse: ...


__all__ = ["Target", "TargetError", "TargetResponse"]
