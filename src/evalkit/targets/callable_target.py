"""In-process target: wraps a Python callable."""

from __future__ import annotations

import time
from collections.abc import Callable

from evalkit.goldens import GoldenCase
from evalkit.targets.base import TargetError, TargetResponse

# The callable answers one case. It returns the output only; CallableTarget
# owns the timing so latency is measured identically across target kinds.
CallableFn = Callable[[GoldenCase], list[str] | str]


class CallableTarget:
    """Evaluate an in-process function.

    Used for local rankers, for replaying a frozen fixture, and in tests. The
    function is called once per case and must return either a ranked list of
    ids or a text answer.
    """

    def __init__(self, fn: CallableFn, name: str) -> None:
        if not callable(fn):
            raise TargetError(f"CallableTarget({name!r}): fn must be callable")
        if not name:
            raise TargetError("CallableTarget requires a non-empty name")
        self._fn = fn
        self.name = name

    def invoke(self, case: GoldenCase) -> TargetResponse:
        started = time.perf_counter()
        try:
            output = self._fn(case)
        except Exception as exc:
            raise TargetError(f"{self.name}: case {case.id!r} raised {exc!r}") from exc
        latency_ms = (time.perf_counter() - started) * 1000

        if not isinstance(output, (list, str)):
            raise TargetError(
                f"{self.name}: case {case.id!r} returned {type(output).__name__}; "
                f"expected a list of ids or a string"
            )
        if isinstance(output, list) and not all(isinstance(x, str) for x in output):
            raise TargetError(
                f"{self.name}: case {case.id!r} returned a list containing non-strings"
            )

        return TargetResponse(output=output, latency_ms=latency_ms)

    def __repr__(self) -> str:
        return f"<CallableTarget {self.name!r}>"


__all__ = ["CallableFn", "CallableTarget"]
