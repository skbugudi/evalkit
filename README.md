# evalkit

Per-query eval results and paired-bootstrap significance testing for retrieval
and LLM systems.

Answers the question most eval harnesses can't: **did that change actually
improve anything, or did the number just move?**

```python
from evalkit import run, paired_bootstrap

baseline = run("baseline", search_v1, queries, qrels, ["recall@10", "ndcg@10"])
candidate = run("candidate", search_v2, queries, qrels, ["recall@10", "ndcg@10"])

v = paired_bootstrap(candidate, baseline, "ndcg@10")
print(
    f"{v.observed:+.4f}  95% CI [{v.ci_low:+.4f}, {v.ci_high:+.4f}]  p={v.p_value:.4f}"
)
# +0.0207  95% CI [+0.0106, +0.0320]  p=0.0003
if not v.significant:
    raise SystemExit("difference is within noise — don't ship on this evidence")
```

## Install

```bash
uv add "evalkit @ git+https://github.com/skbugudi/evalkit"
# or
pip install "evalkit @ git+https://github.com/skbugudi/evalkit"
```

Python 3.12+. One runtime dependency: numpy.

## Why

**1. Aggregates hide the thing you need to know.** A mean tells you a system
scores 0.7377. It can't tell you *which* queries it won or lost, so it can't
tell you whether A beats B or merely averages higher. Two systems with identical
means can disagree on every single query.

This isn't hypothetical. On real SciFact data a hybrid retriever beat a dense one
on the aggregate (+0.0091 nDCG) while **losing on more queries than it won** —
14 wins, 16 losses, 70 ties. The aggregate said ship it. It was noise (p = 0.65).

**2. "The number went up" is not evidence.** A paired bootstrap resamples your
query set with replacement 10,000 times and reports the spread. If the 95%
interval straddles zero, a different sample of queries could plausibly have
reversed your verdict.

**3. Underpowered evals produce meaningless nulls.** Simulated at n=100:

| true effect | detected |
|---|---|
| +0.02 | 12% of the time |
| +0.05 | 60% |
| +0.10 | 100% |

A 3-point improvement is *missed more often than found* at n=100. Knowing that
before you run tells you whether the eval is worth running at all.

## API

### `run(name, retriever, queries, qrels, metrics) -> RunResult`

```python
@dataclass
class QueryResult:
    query_id: str
    retrieved: list[str]
    metrics: dict[str, float]  # {"recall@1": 1.0, "ndcg@10": 0.63}


@dataclass
class RunResult:
    name: str
    per_query: list[QueryResult]  # always retained

    def mean(self, metric: str) -> float: ...  # aggregates are DERIVED
```

- **`retriever`** — any callable `(query) -> list[str]`, ids best first.
- **`queries`** — any objects exposing `.id`. Bring your own type.
- **`qrels`** — `dict[str, set[str]]`, query id to relevant ids.
- **`metrics`** — spec strings parsed against a registry: `"recall@10"`,
  `"ndcg@10"`. Add your own with `METRICS["precision"] = precision_at_k`.

A query missing from `qrels` **raises** rather than scoring 0.0. Silently
scoring an unjudged query as zero makes a broken eval look like a worse system,
which sends you to debug the model when the harness is what broke.

### `paired_bootstrap(a, b, metric, n_resamples=10_000, seed=42) -> BootstrapResult`

Returns `observed`, `ci_low`, `ci_high`, `p_value`, and `significant`, plus
provenance (`metric`, `name_a`, `name_b`, `n_queries`, `n_resamples`).

**Paired is load-bearing.** It resamples query *ids* and looks up both systems'
scores for those same ids. Query difficulty dominates the variance, and pairing
subtracts it out before the statistics see it — comparing independently drawn
samples throws away most of your power. Alignment is by query id, never by row
position; there's a test asserting that shuffling one system's rows changes
nothing.

Implementation details that matter:

- CI from percentiles of the resampled distribution.
- p-value from a **centred** null (`resampled - observed`), which simulates a
  world where the two systems are equivalent.
- `p = (extreme + 1) / (n_resamples + 1)` — floors p at 1/10001 rather than
  reporting exactly 0. Never seeing something in 10,000 draws is evidence it's
  rare, not impossible.

**Cost:** the bootstrap resamples results you already collected. It never
re-runs a query, so 10,000 resamples cost nothing beyond CPU. Run the eval once,
persist the per-query rows, bootstrap offline as often as you like.

### `corpus` — optional BEIR loaders

`load_corpus()`, `load_queries()`, `load_qrels()` read BEIR-format JSONL and TSV.
Convenience only; `run()` never requires them.

> **Known limitation:** `corpus.DATA` resolves relative to the installed module,
> so the loaders only work from a source checkout with a sibling `data/`
> directory. If you're bringing your own data — which you are, if you installed
> this as a package — build `queries` and `qrels` yourself. See
> [examples/custom_client](examples/custom_client/). Making the data root
> configurable is tracked as the first API change.

## Example

[examples/custom_client](examples/custom_client/) evaluates an HTTP-style client
against a hand-written golden set, with no network. Run it:

```bash
uv run python examples/custom_client/evaluate.py
```

```
metric        baseline  candidate    delta
------------------------------------------
recall@1        0.2000     0.7000  +0.5000
ndcg@10         0.7750     1.0000  +0.2250

Paired bootstrap (10,000 resamples):
  recall@1   +0.5000  95% CI [+0.1000, +0.9000]  p=0.0203  REAL
  recall@5   +0.0000  95% CI [+0.0000, +0.0000]  p=1.0000  not significant
  ndcg@10    +0.2250  95% CI [+0.0899, +0.3566]  p=0.0006  REAL
```

## Development

```bash
uv sync
uv run pytest          # 38 tests
uv run mypy src        # strict
uv run ruff check .
```

The four core modules are copied verbatim from a verified source and are
deliberately byte-identical to it — `ruff` line-length is pinned to 88 so
formatting never rewrites them.

The significance tests are worth reading before trusting the statistics: they
construct systems whose answer is known in advance (one better on every query;
a system compared against itself) and assert the bootstrap agrees. Calibration
was also checked by simulation — 300 trials under a true null produced a 7.7%
false-positive rate against a nominal 5%, which is the mild anti-conservatism
the percentile bootstrap is known for at n≈100. Treat a borderline p = 0.04 with
proportionate caution.

## License

MIT
