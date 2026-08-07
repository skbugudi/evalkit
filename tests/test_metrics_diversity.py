"""Diversity aggregates.

Three decisions are load-bearing and each has a test that fails if it is
reversed: the denominator is **query count**, ids are **deduped within one
response**, and `top_k` **windows the visible slots**.
"""

from __future__ import annotations

import pytest

from evalkit.metrics.diversity import entropy, max_item_share, register_diversity_metric
from evalkit.registry import RegistryError, get_aggregate, registered
from evalkit.results import CaseResult
from evalkit.targets import TargetResponse


def rows(*outputs: list[str]) -> list[CaseResult]:
    return [
        CaseResult.from_response(
            f"q{i}", TargetResponse(output=list(out), latency_ms=1.0), {}
        )
        for i, out in enumerate(outputs)
    ]


def test_the_bare_and_windowed_names_are_registered() -> None:
    names = registered()["aggregates"]
    assert "max_item_share" in names
    assert "entropy" in names
    for k in (1, 3, 10):
        assert f"max_item_share@{k}" in names


# ─── the denominator is query count, not slot count ──────────────────────────


def test_share_is_the_fraction_of_queries_not_the_fraction_of_slots() -> None:
    """Ten queries return three items each. `hero` appears once in four of them.

    Query-count denominator: 4/10 = 0.40 — "40% of users saw it".
    Slot-count denominator: 4/30 = 0.13 — dilutes exactly the signal the
    question asks about, and would slip under a 30% concentration gate.
    """
    data = [["hero", f"a{i}", f"b{i}"] for i in range(4)]
    data += [[f"c{i}", f"d{i}", f"e{i}"] for i in range(6)]
    assert len(data) == 10
    assert max_item_share(rows(*data)) == pytest.approx(0.40)


def test_variable_length_responses_do_not_move_the_denominator() -> None:
    """One query returning 50 items must not shrink another item's share —
    which a slot-count denominator would do."""
    data = [["hero"], ["hero"], [f"x{i}" for i in range(50)], ["y"]]
    assert max_item_share(rows(*data)) == pytest.approx(0.5)


def test_an_item_repeated_inside_one_response_counts_once() -> None:
    """A buggy target that returns the same id three times must not look like
    three times the concentration."""
    assert max_item_share(rows(["hero", "hero", "hero"], ["a", "b", "c"])) == 0.5


def test_an_item_in_every_query_is_total_concentration() -> None:
    assert max_item_share(rows(["hero", "a"], ["hero", "b"], ["hero", "c"])) == 1.0


# ─── the top_k window ────────────────────────────────────────────────────────


def test_top_k_scores_only_the_visible_slots() -> None:
    """`hero` is 4th in every response: ubiquitous overall, invisible at @3."""
    data = [[f"a{i}", f"b{i}", f"c{i}", "hero"] for i in range(5)]
    assert max_item_share(rows(*data)) == 1.0
    assert max_item_share(rows(*data), top_k=3) == pytest.approx(0.2)


def test_the_registered_windowed_variant_uses_its_k() -> None:
    """`hero` is last in every response, so it is inside @10 and outside @1."""
    data = [["a", "b", "c", "hero"]] * 5
    assert get_aggregate("max_item_share@10")(rows(*data)) == 1.0
    assert get_aggregate("max_item_share@1")(rows(*data)) == 1.0  # "a" is always first
    hero_only = [["x", "y", "z", "hero"], ["p", "q", "r", "hero"]]
    assert get_aggregate("max_item_share@10")(rows(*hero_only)) == 1.0
    assert get_aggregate("max_item_share@3")(rows(*hero_only)) == pytest.approx(0.5)


def test_top_k_actually_drops_the_tail() -> None:
    data = [["a", "hero"], ["b", "hero"], ["c", "hero"]]
    assert max_item_share(rows(*data)) == 1.0
    assert max_item_share(rows(*data), top_k=1) == pytest.approx(1 / 3)


# ─── empties ─────────────────────────────────────────────────────────────────


def test_an_empty_run_is_zero() -> None:
    assert max_item_share([]) == 0.0
    assert entropy([]) == 0.0


def test_responses_that_returned_nothing_leave_the_denominator() -> None:
    """A query that returned no items cannot have shown anyone the same thing;
    counting it would dilute the share of a genuinely over-served item."""
    assert max_item_share(rows(["hero"], ["hero"], [], [])) == 1.0


# ─── entropy ─────────────────────────────────────────────────────────────────


def test_a_perfectly_even_spread_is_one() -> None:
    assert entropy(rows(["a"], ["b"], ["c"], ["d"])) == pytest.approx(1.0)


def test_a_single_item_everywhere_is_zero() -> None:
    assert entropy(rows(["hero"], ["hero"], ["hero"])) == 0.0


def test_a_skewed_spread_sits_between() -> None:
    even = entropy(rows(["a"], ["b"], ["c"], ["d"]))
    skewed = entropy(rows(["a"], ["a"], ["a"], ["d"]))
    assert 0.0 < skewed < even


def test_entropy_is_normalised_so_catalogue_sizes_compare() -> None:
    """Raw Shannon bits grow with the catalogue: 4 even items is 2 bits, 8 is 3.
    Normalised, both are 1.0 — which is what makes a gate threshold portable."""
    four = entropy(rows(*[[c] for c in "abcd"]))
    eight = entropy(rows(*[[c] for c in "abcdefgh"]))
    assert four == pytest.approx(eight) == pytest.approx(1.0)


# ─── the extension point ─────────────────────────────────────────────────────


def test_a_client_can_register_another_window() -> None:
    name = register_diversity_metric("entropy", 5)
    assert name == "entropy@5"
    assert get_aggregate(name)(rows(["a"], ["b"])) == pytest.approx(1.0)


def test_registering_an_existing_window_raises() -> None:
    with pytest.raises(RegistryError, match="already registered"):
        register_diversity_metric("max_item_share", 3)
