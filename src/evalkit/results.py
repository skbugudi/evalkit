"""`CaseResult` — one row of a target-path run.

Why this exists rather than a field on `runner.QueryResult`: an aggregate needs
the response *and* the id together, and it must be impossible to pair them
wrongly. The first design passed two parallel sequences — `list[QueryResult]`
and `list[TargetResponse]` — which aligned by index. `TargetResponse` carries no
id, so a harness that emitted them out of order would produce a plausible wrong
number with nothing to catch it, in a package whose entire premise is that
`paired_bootstrap` aligns per-query scores by id.

Attaching the response to the row makes that class of bug unrepresentable: there
is one sequence, and every response arrives already welded to the id it belongs
to.

Subclassing rather than editing `runner.QueryResult` keeps `runner.py` and
`significance.py` frozen as the spec requires. `paired_bootstrap` only reads
`.query_id` and `.metrics`, both inherited, so a run made of `CaseResult` rows
flows through the existing statistics unchanged — and `RunResult.per_query`
accepts them by subtyping.
"""

from __future__ import annotations

from dataclasses import dataclass

from evalkit.runner import QueryResult
from evalkit.targets import TargetResponse


@dataclass
class CaseResult(QueryResult):
    """A QueryResult that carries the response that produced it.

    `retrieved` is inherited and kept as the ranked-id projection of
    `response.output`, because the frozen retrieval path reads it. Build these
    with `from_response` so the two can never disagree.
    """

    response: TargetResponse

    @classmethod
    def from_response(
        cls,
        case_id: str,
        response: TargetResponse,
        metrics: dict[str, float],
    ) -> CaseResult:
        """Build a row, projecting `response.output` into `retrieved`.

        A text output projects to an empty `retrieved`: there are no ranked ids
        to record. That is not a silent zero — no retrieval metric can be
        computed from text in the first place, and asking for one raises in
        `TargetResponse.ranked_ids`.
        """
        retrieved = response.output if isinstance(response.output, list) else []
        return cls(
            query_id=case_id,
            retrieved=list(retrieved),
            metrics=dict(metrics),
            response=response,
        )


__all__ = ["CaseResult"]
