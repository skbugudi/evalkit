"""Extension points. Client projects add behaviour by decorating their own
functions — never by editing anything inside `evalkit`.

Three registries, because three genuinely different signatures exist:

    @register_metric("recall@1", higher_is_better=True)
    @register_aggregate("latency_p95", higher_is_better=False)
    @register_loader("jsonl")

A per-case metric scores one response against one golden. An aggregate needs the
whole run at once — a percentile or a concentration share cannot be computed one
row at a time. Keeping them apart means each callable has one honest signature
instead of a union that defeats `mypy --strict`.

**`higher_is_better` is required and keyword-only.** Which direction counts as a
regression is a property of the metric, not of the check that reads it: recall
falling is a regression, a hallucination count falling is an improvement, and
`max_item_share` and `entropy` point opposite ways on the same run. Nothing
outside the metric can know. Defaulting it to True would mean the first
lower-is-better metric anyone registers silently gates backwards — a regression
gate that passes the exact change it exists to block, which is worse than no
gate because it reads as coverage.

Registration is fail-loud: a duplicate name raises rather than silently
replacing, and an unknown name raises with the list of what is registered.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import cycle guard, types only
    from evalkit.goldens import GoldenCase, GoldenSet
    from evalkit.results import CaseResult
    from evalkit.targets import TargetResponse

# NOTE: `runner.MetricFn` is a different, older shape — (retrieved, relevant, k).
# These names are deliberately distinct so the two never get confused.
CaseMetricFn = Callable[["TargetResponse", "GoldenCase"], float]

# An aggregate receives ONE sequence of rows, each already carrying the response
# that produced it (see results.CaseResult). Two parallel sequences would align
# by index, and TargetResponse carries no id — a mis-ordering would silently
# produce a plausible wrong number in the one place this package cannot afford
# it, since per-query id alignment is what paired_bootstrap's power depends on.
AggregateFn = Callable[[Sequence["CaseResult"]], float]

LoaderFn = Callable[[Path], "GoldenSet"]

_METRICS: dict[str, CaseMetricFn] = {}
_AGGREGATES: dict[str, AggregateFn] = {}
_LOADERS: dict[str, LoaderFn] = {}

# Shared across both metric tables, which is safe because `_claim` keeps those
# two namespaces disjoint. One table means `polarity()` needs no dispatch.
_POLARITY: dict[str, bool] = {}


class RegistryError(RuntimeError):
    """Raised on duplicate registration or lookup of an unknown name."""


def _claim(
    table: Mapping[str, object],
    name: str,
    kind: str,
    exclusive_with: Mapping[str, object] | None = None,
) -> None:
    """Reserve `name` in `table`, refusing duplicates.

    `exclusive_with` is passed explicitly rather than inferred from the table's
    identity: an inferred rule is a denylist that silently does the wrong thing
    the day a fourth registry is added.
    """
    if not name:
        raise RegistryError(f"{kind} name must be a non-empty string")
    if name in table:
        raise RegistryError(
            f"{kind} {name!r} is already registered. Names are global; "
            f"pick another or remove the earlier registration."
        )
    # A name registered as both a per-case metric and an aggregate would make
    # `checks.py` resolution ambiguous, so those namespaces are kept disjoint.
    if exclusive_with is not None and name in exclusive_with:
        raise RegistryError(
            f"{name!r} is already registered in the other metric namespace; "
            f"a name may be a per-case metric or an aggregate, not both."
        )


def register_metric[M: CaseMetricFn](
    name: str, *, higher_is_better: bool
) -> Callable[[M], M]:
    """Register a per-case metric: (TargetResponse, GoldenCase) -> float.

    `higher_is_better` says which direction is a regression. See the module
    docstring for why it has no default.
    """

    def decorate(fn: M) -> M:
        # _claim first: a rejected registration must leave nothing behind, or a
        # later polarity() would answer for a function that was never installed.
        _claim(_METRICS, name, "metric", exclusive_with=_AGGREGATES)
        _METRICS[name] = fn
        _POLARITY[name] = higher_is_better
        return fn

    return decorate


def register_aggregate[A: AggregateFn](
    name: str, *, higher_is_better: bool
) -> Callable[[A], A]:
    """Register a whole-run metric: (Sequence[CaseResult]) -> float."""

    def decorate(fn: A) -> A:
        _claim(_AGGREGATES, name, "aggregate", exclusive_with=_METRICS)
        _AGGREGATES[name] = fn
        _POLARITY[name] = higher_is_better
        return fn

    return decorate


def register_loader[L: LoaderFn](name: str) -> Callable[[L], L]:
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


def polarity(name: str) -> bool:
    """True when a higher value of `name` is a better run.

    The gate reads this to decide which direction of change is a regression.
    Unknown names raise rather than assuming a direction: a wrong guess here
    produces a gate that passes regressions silently.
    """
    if name not in _POLARITY:
        known = ", ".join(sorted(_POLARITY)) or "(none registered)"
        raise RegistryError(f"unknown metric {name!r}. Registered: {known}")
    return _POLARITY[name]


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
    _POLARITY.clear()


__all__ = [
    "AggregateFn",
    "CaseMetricFn",
    "LoaderFn",
    "RegistryError",
    "get_aggregate",
    "get_loader",
    "get_metric",
    "is_aggregate",
    "polarity",
    "register_aggregate",
    "register_loader",
    "register_metric",
    "registered",
    "resolve",
]
