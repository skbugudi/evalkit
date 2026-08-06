# Custom client — evaluating a live HTTP API

`corpus.py` loads BEIR-format data, but nothing in `run()` requires it. This
example evaluates an arbitrary HTTP endpoint against a hand-written golden set,
which is the shape most product teams actually need.

Two things are true of every evalkit integration:

1. **A query object only needs an `.id`.** Any object works — a dataclass, a
   pydantic model, a namedtuple. `run()` uses `.id` to look up judgments and
   passes the whole object to your retriever.
2. **A retriever is any callable `(query) -> list[str]`** returning ids best
   first. What happens inside — HTTP, a local ranker, an LLM call — is yours.

## Run it

```bash
uv run python examples/custom_client/evaluate.py
```

It uses a fake in-process client so it runs with no network. Swap `FakeClient`
for a real `httpx`/`requests` call and the rest is unchanged.

## The pattern

```python
baseline = run("baseline", retriever_a, queries, qrels, ["recall@5", "ndcg@10"])
candidate = run("candidate", retriever_b, queries, qrels, ["recall@5", "ndcg@10"])

verdict = paired_bootstrap(candidate, baseline, "ndcg@10")
if verdict.significant:
    print(f"real improvement: {verdict.observed:+.4f}")
else:
    print("difference is within noise — do not ship on this evidence")
```

## Why the bootstrap and not just the mean

The mean will always move. The question is whether it moved for a reason. On
real data, a system that was **ahead on the aggregate** (+0.0091 nDCG) turned out
to be **behind on the query count** — 14 wins, 16 losses, 70 ties. The aggregate
said ship it; the per-query view said the difference was noise, and the bootstrap
put a number on that (p = 0.65).

## Cost note

`paired_bootstrap` resamples results you have already collected. It never
re-runs a query, so 10,000 resamples cost nothing beyond CPU. Run your eval
once, persist the per-query rows, and bootstrap offline as often as you like.
