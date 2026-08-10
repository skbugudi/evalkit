"""Registry: registration is fail-loud, lookup names what's available."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from evalkit import registry
from evalkit.goldens import GoldenCase, GoldenSet
from evalkit.registry import (
    RegistryError,
    get_loader,
    get_metric,
    is_aggregate,
    register_aggregate,
    register_loader,
    register_metric,
    registered,
    resolve,
)


@pytest.fixture(autouse=True)
def _isolate_registries() -> Iterator[None]:
    """Each test gets clean registries, then the real ones are restored."""
    saved = (
        dict(registry._METRICS),
        dict(registry._AGGREGATES),
        dict(registry._LOADERS),
        dict(registry._POLARITY),
    )
    registry._reset_for_tests()
    yield
    registry._reset_for_tests()
    registry._METRICS.update(saved[0])
    registry._AGGREGATES.update(saved[1])
    registry._LOADERS.update(saved[2])
    registry._POLARITY.update(saved[3])


def test_registered_metric_is_retrievable() -> None:
    @register_metric("m", higher_is_better=True)
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    assert get_metric("m") is _m


def test_decorator_returns_the_original_function() -> None:
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    assert register_metric("m", higher_is_better=True)(_m) is _m


def test_duplicate_registration_raises() -> None:
    @register_metric("dup", higher_is_better=True)
    def _a(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    with pytest.raises(RegistryError, match="already registered"):

        @register_metric("dup", higher_is_better=True)
        def _b(response, case) -> float:  # type: ignore[no-untyped-def]
            return 2.0


def test_a_name_cannot_be_both_per_case_and_aggregate() -> None:
    """Otherwise checks.py resolution would be ambiguous."""

    @register_metric("clash", higher_is_better=True)
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    with pytest.raises(RegistryError, match="not both"):

        @register_aggregate("clash", higher_is_better=True)
        def _a(pairs: Sequence[Any]) -> float:
            return 1.0


def test_unknown_lookup_lists_what_is_registered() -> None:
    @register_metric("recall@1", higher_is_better=True)
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    with pytest.raises(RegistryError, match=r"unknown metric 'nope'.*recall@1"):
        get_metric("nope")


def test_unknown_lookup_with_empty_registry_says_so() -> None:
    with pytest.raises(RegistryError, match="none registered"):
        get_metric("anything")


def test_empty_name_is_rejected() -> None:
    with pytest.raises(RegistryError, match="non-empty"):
        register_metric("", higher_is_better=True)(lambda r, c: 1.0)


def test_resolve_finds_either_namespace_and_is_aggregate_distinguishes() -> None:
    @register_metric("per_case", higher_is_better=True)
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    @register_aggregate("whole_run", higher_is_better=True)
    def _a(pairs: Sequence[Any]) -> float:
        return 2.0

    assert resolve("per_case") is _m
    assert resolve("whole_run") is _a
    assert is_aggregate("whole_run") is True
    assert is_aggregate("per_case") is False


def test_loader_namespace_is_separate_from_metrics() -> None:
    """A loader may share a name with a metric; they're never resolved together."""

    @register_metric("shared", higher_is_better=True)
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    @register_loader("shared")
    def _l(path):  # type: ignore[no-untyped-def]
        return None

    assert get_loader("shared") is _l


def test_registered_snapshot_reports_all_three_namespaces() -> None:
    register_metric("m", higher_is_better=True)(lambda r, c: 1.0)
    register_aggregate("a", higher_is_better=True)(lambda pairs: 1.0)
    register_loader("l")(lambda p: GoldenSet([GoldenCase(id="x", query="q")]))

    assert registered() == {"metrics": ["m"], "aggregates": ["a"], "loaders": ["l"]}


# ─── polarity ────────────────────────────────────────────────────────────────
#
# Which direction is "worse" is a property of the metric, not of the check that
# reads it. recall going down is a regression; hallucination_count going down is
# an improvement. Nothing else in the system can know which.


def test_polarity_is_required_not_defaulted() -> None:
    """Defaulting to True means the first lower-is-better metric anyone
    registers silently gates backwards — a regression gate that passes a
    regression is worse than no gate."""
    with pytest.raises(TypeError):
        register_metric("m")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        register_aggregate("a")  # type: ignore[call-arg]


def test_polarity_is_keyword_only() -> None:
    """A positional bool at a call site reads as `register_metric("x", True)`,
    which says nothing about what True means."""
    with pytest.raises(TypeError):
        register_metric("m", True)  # type: ignore[call-arg]


def test_polarity_round_trips_for_both_tables() -> None:
    register_metric("up", higher_is_better=True)(lambda r, c: 1.0)
    register_aggregate("down", higher_is_better=False)(lambda rows: 1.0)

    assert registry.polarity("up") is True
    assert registry.polarity("down") is False


def test_polarity_of_an_unknown_metric_raises() -> None:
    with pytest.raises(RegistryError, match="unknown metric"):
        registry.polarity("never_registered")


def test_a_failed_registration_leaves_no_polarity_behind() -> None:
    """Otherwise a duplicate-name error would half-register the metric, and the
    next lookup would answer for a function that was never installed."""
    register_metric("dup", higher_is_better=True)(lambda r, c: 1.0)
    with pytest.raises(RegistryError):
        register_metric("dup", higher_is_better=False)(lambda r, c: 2.0)
    assert registry.polarity("dup") is True
