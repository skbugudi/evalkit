"""Metrics.

`core` holds the verified retrieval functions, copied byte-identical from the
source project and re-exported here so `from evalkit.metrics import recall_at_k`
resolves exactly as it did before this became a package — `runner.py` depends on
that import and is frozen.

Importing this package registers the built-in metrics. `judge` is imported for
its class only; an LLMJudge is registered by the client under whatever name its
config uses, because the rubric and model are the client's choice.
"""

from evalkit.metrics.core import ndcg_at_k, recall_at_k

# Imported for their registration side effects.
from evalkit.metrics import diversity, latency, retrieval  # noqa: F401  (isort: skip)
from evalkit.metrics.diversity import entropy, max_item_share
from evalkit.metrics.judge import JudgeError, LLMJudge
from evalkit.metrics.latency import percentile

__all__ = [
    "JudgeError",
    "LLMJudge",
    "entropy",
    "max_item_share",
    "ndcg_at_k",
    "percentile",
    "recall_at_k",
]
