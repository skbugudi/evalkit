"""Targets — the systems under evaluation.

A target is anything that can answer a GoldenCase. evalkit ships two:
`CallableTarget` for in-process Python, `HttpTarget` for a live service. A
client project can supply its own by satisfying the `Target` protocol, without
editing anything in this package.

`TargetResponse.raw` is kept whole and persisted into the run artifact, so a
metric added months later can be computed against results already collected
without re-running (and re-paying for) the eval.
"""

from evalkit.targets.base import Target, TargetError, TargetResponse
from evalkit.targets.callable_target import CallableTarget
from evalkit.targets.http_target import HttpTarget

__all__ = ["CallableTarget", "HttpTarget", "Target", "TargetError", "TargetResponse"]
