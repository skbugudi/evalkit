"""evalkit — per-query eval results and paired-bootstrap significance testing.

The two ideas this package exists for:

1. **Keep per-query results, not just aggregates.** An aggregate tells you a
   system scores 0.7377. It cannot tell you which queries it won or lost, so it
   cannot tell you whether system A beats system B or merely averages higher.
   Two systems with identical means can disagree on every single query.

2. **Ask whether a difference is real.** A paired bootstrap resamples your query
   set with replacement, so you can say "this change is worth +0.021 nDCG,
   95% CI [+0.011, +0.032], p=0.0003" instead of "the number went up".

Minimal use:

    from evalkit import run, paired_bootstrap

    baseline = run("baseline", retriever_a, queries, qrels, ["recall@10"])
    candidate = run("candidate", retriever_b, queries, qrels, ["recall@10"])

    verdict = paired_bootstrap(candidate, baseline, "recall@10")
    print(verdict.observed, verdict.ci_low, verdict.ci_high, verdict.p_value)
    if verdict.significant:
        ...

`corpus` is a convenience loader for BEIR-format data (JSONL + TSV qrels) and is
optional — `run()` accepts any objects exposing `.id`, so you can bring your own
query type. See examples/custom_client for a non-BEIR integration.
"""

from evalkit.checks import CheckError, CheckSpec, compare, load_checks
from evalkit.corpus import Doc, Query, load_corpus, load_qrels, load_queries

# Importing goldens registers the built-in jsonl/yaml/csv loaders.
from evalkit.goldens import GoldenCase, GoldenError, GoldenSet, load_goldens
from evalkit.metrics import ndcg_at_k, recall_at_k
from evalkit.registry import (
    AggregateFn,
    CaseMetricFn,
    LoaderFn,
    RegistryError,
    polarity,
    register_aggregate,
    register_loader,
    register_metric,
    registered,
)
from evalkit.results import CaseResult
from evalkit.runner import (
    DEFAULT_METRICS,
    METRICS,
    MetricFn,
    QueryResult,
    Retriever,
    RunResult,
    run,
)
from evalkit.significance import BootstrapResult, paired_bootstrap
from evalkit.targets import (
    CallableTarget,
    HttpTarget,
    Target,
    TargetError,
    TargetResponse,
)

__version__ = "0.1.0"

# Grouped by purpose in the docstring above; sorted here so the list stays
# mechanically checkable.
__all__ = [
    "DEFAULT_METRICS",
    "METRICS",
    "AggregateFn",
    "BootstrapResult",
    "CallableTarget",
    "CaseMetricFn",
    "CaseResult",
    "CheckError",
    "CheckSpec",
    "Doc",
    "GoldenCase",
    "GoldenError",
    "GoldenSet",
    "HttpTarget",
    "LoaderFn",
    "MetricFn",
    "Query",
    "QueryResult",
    "RegistryError",
    "Retriever",
    "RunResult",
    "Target",
    "TargetError",
    "TargetResponse",
    "__version__",
    "compare",
    "load_checks",
    "load_corpus",
    "load_goldens",
    "load_qrels",
    "load_queries",
    "ndcg_at_k",
    "paired_bootstrap",
    "polarity",
    "recall_at_k",
    "register_aggregate",
    "register_loader",
    "register_metric",
    "registered",
    "run",
]
