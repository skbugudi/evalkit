"""Extension points. Client projects add behaviour by decorating their own
functions — never by editing anything inside `evalkit`.

Three registries, because three genuinely different signatures exist:

    @register_metric("recall@1")     (TargetResponse, GoldenCase) -> float
    @register_aggregate("latency_p95")  (rows, responses)         -> float
    @register_loader("jsonl")        (Path)                       -> GoldenSet

A per-case metric scores one response against one golden. An aggregate needs the
whole run at once — a percentile or a concentration share cannot be computed one
row at a time. Keeping them apart means each callable has one honest signature
instead of a union that defeats `mypy --strict`.

Registration is fail-loud: a duplicate name raises rather than silently
replacing, and an unknown name raises with the list of what is registered.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:  # pragma: no cover - import cycle guard, types only
    from evalkit.goldens import GoldenCase, GoldenSet
    from evalkit.runner import QueryResult
    from evalkit.targets import TargetResponse

# NOTE: `runner.MetricFn` is a different, older shape — (retrieved, relevant, k).
# These names are deliberately distinct so the two never get confused.
CaseMetricFn = Callable[["TargetResponse", "GoldenCase"], float]
AggregateFn = Callable[[Sequence["QueryResult"], Sequence["TargetResponse"]], float]
LoaderFn = Callable[[Path], "GoldenSet"]

_METRICS: dict[str, CaseMetricFn] = {}
_AGGREGATES: dict[str, AggregateFn] = {}
_LOADERS: dict[str, LoaderFn] = {}

M = TypeVar("M", bound=CaseMetricFn)
A = TypeVar("A", bound=AggregateFn)
L = TypeVar("L", bound=LoaderFn)


class RegistryError(RuntimeError):
    """Raised on duplicate registration or lookup of an unknown name."""


def _claim(table: Mapping[str, object], name: str, kind: str) -> None:
    if not name:
        raise RegistryError(f"{kind} name must be a non-empty string")
    if name in table:
        raise RegistryError(
            f"{kind} {name!r} is already registered. Names are global; "
            f"pick another or remove the earlier registration."
        )
    # A name registered as both a per-case metric and an aggregate would make
    # `checks.py` resolution ambiguous, so the namespaces are kept disjoint.
    other = _AGGREGATES if table is _METRICS else _METRICS
    if table is not _LOADERS and name in other:
        raise RegistryError(
            f"{name!r} is already registered in the other metric namespace; "
            f"a name may be a per-case metric or an aggregate, not both."
        )


def register_metric(name: str) -> Callable[[M], M]:
    """Register a per-case metric: (TargetResponse, GoldenCase) -> float."""

    def decorate(fn: M) -> M:
        _claim(_METRICS, name, "metric")
        _METRICS[name] = fn
        return fn

    return decorate


def register_aggregate(name: str) -> Callable[[A], A]:
    """Register a whole-run metric: (rows, responses) -> float."""

    def decorate(fn: A) -> A:
        _claim(_AGGREGATES, name, "aggregate")
        _AGGREGATES[name] = fn
        return fn

    return decorate


def register_loader(name: str) -> Callable[[L], L]:
    """Register a golden-set loader: (Path) -> GoldenSet."""

    def decorate(fn: L) -> L:
        _claim(_LOADERS, name, "loader")
        _LOADERS[name] = fn
        return fn

    return decorate


def _lookup[T](table: Mapping[str, T], name: str, kind: str) -> T:
    if name not in table:
        known = ", ".join(sorted(table)) or "(none registered)"
        raise RegistryError(f"unknown {kind} {name!r}. Registered: {known}")
    return table[name]


def get_metric(name: str) -> CaseMetricFn:
    return _lookup(_METRICS, name, "metric")


def get_aggregate(name: str) -> AggregateFn:
    return _lookup(_AGGREGATES, name, "aggregate")


def get_loader(name: str) -> LoaderFn:
    return _lookup(_LOADERS, name, "loader")


def is_aggregate(name: str) -> bool:
    """True when `name` names a whole-run metric rather than a per-case one."""
    return name in _AGGREGATES


def resolve(name: str) -> CaseMetricFn | AggregateFn:
    """Resolve a metric name from either namespace. Used by checks.py."""
    if name in _METRICS:
        return _METRICS[name]
    if name in _AGGREGATES:
        return _AGGREGATES[name]
    known = ", ".join(sorted({*_METRICS, *_AGGREGATES})) or "(none registered)"
    raise RegistryError(f"unknown metric {name!r}. Registered: {known}")


def registered() -> dict[str, list[str]]:
    """Snapshot of every registered name, for error messages and `--list`."""
    return {
        "metrics": sorted(_METRICS),
        "aggregates": sorted(_AGGREGATES),
        "loaders": sorted(_LOADERS),
    }


def _reset_for_tests() -> None:
    """Clear all registries. Test-only; never call from library code."""
    _METRICS.clear()
    _AGGREGATES.clear()
    _LOADERS.clear()


__all__ = [
    "AggregateFn",
    "CaseMetricFn",
    "LoaderFn",
    "RegistryError",
    "get_aggregate",
    "get_loader",
    "get_metric",
    "is_aggregate",
    "register_aggregate",
    "register_loader",
    "register_metric",
    "registered",
    "resolve",
]
