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
    )
    registry._reset_for_tests()
    yield
    registry._reset_for_tests()
    registry._METRICS.update(saved[0])
    registry._AGGREGATES.update(saved[1])
    registry._LOADERS.update(saved[2])


def test_registered_metric_is_retrievable() -> None:
    @register_metric("m")
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    assert get_metric("m") is _m


def test_decorator_returns_the_original_function() -> None:
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    assert register_metric("m")(_m) is _m


def test_duplicate_registration_raises() -> None:
    @register_metric("dup")
    def _a(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    with pytest.raises(RegistryError, match="already registered"):

        @register_metric("dup")
        def _b(response, case) -> float:  # type: ignore[no-untyped-def]
            return 2.0


def test_a_name_cannot_be_both_per_case_and_aggregate() -> None:
    """Otherwise checks.py resolution would be ambiguous."""

    @register_metric("clash")
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    with pytest.raises(RegistryError, match="not both"):

        @register_aggregate("clash")
        def _a(pairs: Sequence[Any]) -> float:
            return 1.0


def test_unknown_lookup_lists_what_is_registered() -> None:
    @register_metric("recall@1")
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    with pytest.raises(RegistryError, match=r"unknown metric 'nope'.*recall@1"):
        get_metric("nope")


def test_unknown_lookup_with_empty_registry_says_so() -> None:
    with pytest.raises(RegistryError, match="none registered"):
        get_metric("anything")


def test_empty_name_is_rejected() -> None:
    with pytest.raises(RegistryError, match="non-empty"):
        register_metric("")(lambda r, c: 1.0)


def test_resolve_finds_either_namespace_and_is_aggregate_distinguishes() -> None:
    @register_metric("per_case")
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    @register_aggregate("whole_run")
    def _a(pairs: Sequence[Any]) -> float:
        return 2.0

    assert resolve("per_case") is _m
    assert resolve("whole_run") is _a
    assert is_aggregate("whole_run") is True
    assert is_aggregate("per_case") is False


def test_loader_namespace_is_separate_from_metrics() -> None:
    """A loader may share a name with a metric; they're never resolved together."""

    @register_metric("shared")
    def _m(response, case) -> float:  # type: ignore[no-untyped-def]
        return 1.0

    @register_loader("shared")
    def _l(path):  # type: ignore[no-untyped-def]
        return None

    assert get_loader("shared") is _l


def test_registered_snapshot_reports_all_three_namespaces() -> None:
    register_metric("m")(lambda r, c: 1.0)
    register_aggregate("a")(lambda pairs: 1.0)
    register_loader("l")(lambda p: GoldenSet([GoldenCase(id="x", query="q")]))

    assert registered() == {"metrics": ["m"], "aggregates": ["a"], "loaders": ["l"]}
