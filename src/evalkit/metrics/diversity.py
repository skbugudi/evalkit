"""Diversity — whole-run aggregates over what the system actually showed.

**The denominator is query count, not slot count.** If 100 queries each return
3 items and one item appears once in 40 of them, its share is 40%, not 13%. The
product question is "am I showing the same thing to everyone", and a slot-count
denominator dilutes exactly the signal that question asks about. It is also
robust to targets that return variable-length lists, which slot-count is not.

Two rules follow from that framing:

- **Dedupe within a response.** A buggy target returning the same id three
  times must not inflate its share.
- **Optional `top_k` window.** An item at position 10 is not really being
  recommended; `max_item_share@3` scores only the visible slots.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from evalkit.registry import register_aggregate
from evalkit.results import CaseResult


def _query_counts(rows: Sequence[CaseResult], top_k: int | None) -> Counter[str]:
    """item id -> number of queries it appeared in at least once."""
    counts: Counter[str] = Counter()
    for row in rows:
        items = row.retrieved[:top_k] if top_k is not None else row.retrieved
        counts.update(set(items))  # set() = dedupe within one response
    return counts


def max_item_share(rows: Sequence[CaseResult], top_k: int | None = None) -> float:
    """Largest fraction of queries in which any single item appears."""
    considered = [r for r in rows if r.retrieved]
    if not considered:
        return 0.0
    counts = _query_counts(considered, top_k)
    if not counts:
        return 0.0
    return max(counts.values()) / len(considered)


def entropy(rows: Sequence[CaseResult], top_k: int | None = None) -> float:
    """Normalised Shannon entropy of the item distribution, in [0, 1].

    1.0 means every item appears equally often — maximum diversity. 0.0 means a
    single item accounts for everything. Normalising by log2(distinct items)
    makes runs with different catalogue sizes comparable, which the raw bit
    value does not.
    """
    considered = [r for r in rows if r.retrieved]
    if not considered:
        return 0.0
    counts = _query_counts(considered, top_k)
    total = sum(counts.values())
    if total == 0 or len(counts) <= 1:
        # One distinct item is zero diversity, and log2(1) = 0 would divide by
        # zero rather than saying so.
        return 0.0
    bits = -sum((c / total) * math.log2(c / total) for c in counts.values())
    return bits / math.log2(len(counts))


# The two point opposite ways on the same run — concentration is bad, spread is
# good — which is the clearest case for polarity being declared per metric
# rather than inferred from anything.
POLARITY = {"max_item_share": False, "entropy": True}


def register_diversity_metric(base: str, top_k: int) -> str:
    """Register a windowed variant, e.g. `max_item_share@3`.

    Polarity is inherited from the base rather than passed in: a window changes
    which slots are counted, never which direction is worse.
    """
    fn = {"max_item_share": max_item_share, "entropy": entropy}[base]

    def windowed(rows: Sequence[CaseResult]) -> float:
        return fn(rows, top_k=top_k)

    name = f"{base}@{top_k}"
    register_aggregate(name, higher_is_better=POLARITY[base])(windowed)
    return name


# Whole-list variants under the bare name; windowed variants for the slots a
# user actually sees.
register_aggregate("max_item_share", higher_is_better=POLARITY["max_item_share"])(
    max_item_share
)
register_aggregate("entropy", higher_is_better=POLARITY["entropy"])(entropy)
for _k in (1, 3, 10):
    register_diversity_metric("max_item_share", _k)

__all__ = ["POLARITY", "entropy", "max_item_share", "register_diversity_metric"]
