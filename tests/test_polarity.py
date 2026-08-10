"""Polarity of the built-in metrics.

These are the ones the gate will read to decide which direction counts as a
regression. Getting one backwards means a gate that passes the exact change it
exists to block, so each is pinned individually rather than in a loop.
"""

from __future__ import annotations

import pytest

from evalkit.registry import RegistryError, polarity


@pytest.mark.parametrize("name", ["recall@1", "recall@10", "recall@20", "ndcg@10"])
def test_retrieval_metrics_are_higher_is_better(name: str) -> None:
    assert polarity(name) is True


@pytest.mark.parametrize(
    "name", ["latency_p50", "latency_p95", "latency_p99", "latency_mean"]
)
def test_latency_is_lower_is_better(name: str) -> None:
    assert polarity(name) is False


@pytest.mark.parametrize(
    "name", ["max_item_share", "max_item_share@1", "max_item_share@10"]
)
def test_concentration_is_lower_is_better(name: str) -> None:
    """More of the catalogue reaching users is the goal; one item dominating is
    the failure. A higher share is a worse run."""
    assert polarity(name) is False


def test_entropy_is_higher_is_better() -> None:
    """Entropy points the opposite way to max_item_share on the same data —
    which is exactly why polarity cannot be inferred from the module."""
    assert polarity("entropy") is True


def test_a_windowed_variant_inherits_its_base_polarity() -> None:
    assert polarity("max_item_share@3") == polarity("max_item_share")


def test_an_unregistered_name_raises_rather_than_assuming() -> None:
    with pytest.raises(RegistryError):
        polarity("some_custom_metric")
