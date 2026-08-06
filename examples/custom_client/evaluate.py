"""Evaluate a live API against a hand-written golden set.

Runs with no network: FakeClient stands in for the real thing. Replace it with
an httpx/requests call and nothing else changes.

    uv run python examples/custom_client/evaluate.py
"""

from dataclasses import dataclass

from evalkit import paired_bootstrap, run

# ─── 1. Your query type — the only requirement is `.id` ──────────────────────


@dataclass(frozen=True)
class SearchQuery:
    id: str
    text: str
    suburb: str | None = None


# ─── 2. Your golden set — query_id -> the ids that SHOULD come back ──────────

QUERIES = [
    SearchQuery(id="q1", text="cheap pasta", suburb="Newtown"),
    SearchQuery(id="q2", text="date night", suburb="Surry Hills"),
    SearchQuery(id="q3", text="late night ramen", suburb="Sydney CBD"),
    SearchQuery(id="q4", text="brunch", suburb="Bondi"),
    SearchQuery(id="q5", text="pub feed", suburb="Newtown"),
]

QRELS: dict[str, set[str]] = {
    "q1": {"venue_pasta_1", "venue_pasta_2"},
    "q2": {"venue_date_1"},
    "q3": {"venue_ramen_1", "venue_ramen_2"},
    "q4": {"venue_brunch_1"},
    "q5": {"venue_pub_1", "venue_pub_2"},
}


# ─── 3. Your client — swap for real HTTP ─────────────────────────────────────


class FakeClient:
    """Stands in for `httpx.get(f"{base}/api/search", params=...)`.

    `ranking` maps a query id to the ids the system returns, best first.
    """

    def __init__(self, ranking: dict[str, list[str]]) -> None:
        self.ranking = ranking

    def search(self, query: SearchQuery) -> list[str]:
        return self.ranking.get(query.id, [])


# Baseline puts the relevant venue second on three queries.
BASELINE = FakeClient(
    {
        "q1": ["venue_noise_1", "venue_pasta_1", "venue_pasta_2"],
        "q2": ["venue_noise_2", "venue_date_1"],
        "q3": ["venue_ramen_1", "venue_noise_3", "venue_ramen_2"],
        "q4": ["venue_noise_4", "venue_brunch_1"],
        "q5": ["venue_pub_1", "venue_pub_2"],
    }
)

# Candidate promotes the relevant venue to first on those same queries.
CANDIDATE = FakeClient(
    {
        "q1": ["venue_pasta_1", "venue_pasta_2", "venue_noise_1"],
        "q2": ["venue_date_1", "venue_noise_2"],
        "q3": ["venue_ramen_1", "venue_ramen_2", "venue_noise_3"],
        "q4": ["venue_brunch_1", "venue_noise_4"],
        "q5": ["venue_pub_1", "venue_pub_2"],
    }
)


def main() -> None:
    metrics = ["recall@1", "recall@5", "ndcg@10"]

    # 4. A retriever is any callable (query) -> list[str], best first.
    baseline = run("baseline", BASELINE.search, QUERIES, QRELS, metrics)
    candidate = run("candidate", CANDIDATE.search, QUERIES, QRELS, metrics)

    print(f"{'metric':<12}{'baseline':>10}{'candidate':>11}{'delta':>9}")
    print("-" * 42)
    for m in metrics:
        b, c = baseline.mean(m), candidate.mean(m)
        print(f"{m:<12}{b:>10.4f}{c:>11.4f}{c - b:>+9.4f}")

    # 5. Per-query rows are retained, so you can see WHERE it changed.
    print("\nPer-query ndcg@10 (this is what aggregates hide):")
    for b_row, c_row in zip(baseline.per_query, candidate.per_query, strict=True):
        delta = c_row.metrics["ndcg@10"] - b_row.metrics["ndcg@10"]
        marker = "  <-- moved" if abs(delta) > 1e-9 else ""
        print(
            f"  {b_row.query_id}: {b_row.metrics['ndcg@10']:.4f} -> {c_row.metrics['ndcg@10']:.4f}{marker}"
        )

    # 6. Is the difference real, or did the number just move?
    print("\nPaired bootstrap (10,000 resamples):")
    for m in metrics:
        v = paired_bootstrap(candidate, baseline, m)
        verdict = "REAL" if v.significant else "not significant"
        print(
            f"  {m:<10} {v.observed:+.4f}  95% CI [{v.ci_low:+.4f}, {v.ci_high:+.4f}]  "
            f"p={v.p_value:.4f}  {verdict}"
        )

    print(
        "\nNote: n=5 here. Real gates need far more queries — a true +0.05 effect\n"
        "is detected only ~60% of the time at n=100. Check your power before\n"
        "trusting a null result."
    )


if __name__ == "__main__":
    main()
