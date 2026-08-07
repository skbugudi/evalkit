"""LLMJudge — entirely offline.

Every test here injects a fake client. Nothing in this file may reach the
network: a test suite that costs money to run is a test suite people stop
running.

The two decisions worth defending in tests: **the model is required and part of
the cache key**, and **latency is not**. Together they mean swapping judges can
never silently reuse the old judge's scores, while rerunning an unchanged eval
costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from evalkit.goldens import GoldenCase
from evalkit.metrics.judge import TOOL_NAME, JudgeError, LLMJudge
from evalkit.targets import TargetResponse

CASE = GoldenCase(id="q1", query="Why is the sky blue?", expected="Rayleigh scattering")
RESP = TargetResponse(output="Because of Rayleigh scattering.", latency_ms=42.0)
RUBRIC = "Score 5 if the answer is correct and complete, 1 if it is wrong."


@dataclass
class FakeBlock:
    type: str
    name: str
    input: dict[str, Any]


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str = "tool_use"


class FakeMessages:
    def __init__(self, reply: FakeMessage) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeMessage:
        self.calls.append(kwargs)
        return self.reply


@dataclass
class FakeClient:
    """Satisfies the `_AnthropicLike` protocol without importing anthropic."""

    messages: FakeMessages = field(
        default_factory=lambda: FakeMessages(graded(5, "correct"))
    )


def graded(score: int, reason: str = "ok") -> FakeMessage:
    return FakeMessage(
        content=[
            FakeBlock(
                type="tool_use",
                name=TOOL_NAME,
                input={"score": score, "reason": reason},
            )
        ]
    )


def judge(client: FakeClient | None = None, **kw: Any) -> LLMJudge:
    opts: dict[str, Any] = {
        "rubric": RUBRIC,
        "model": "claude-haiku-4-5",
        "client": client or FakeClient(),
    }
    opts.update(kw)
    return LLMJudge(**opts)


# ─── grading ─────────────────────────────────────────────────────────────────


def test_grades_a_response_from_the_tool_call() -> None:
    verdict = judge().grade(RESP, CASE)
    assert verdict["score"] == 5
    assert verdict["reason"] == "correct"
    assert verdict["cached"] is False


def test_the_metric_protocol_returns_a_float() -> None:
    """It must be usable as a registered per-case metric: (response, case) -> float."""
    score = judge()(RESP, CASE)
    assert isinstance(score, float)
    assert score == 5.0


def test_the_tool_call_is_forced_and_strict() -> None:
    """Free-text grading needs a parsing step that can fail halfway through a
    paid run. A forced strict tool call cannot."""
    client = FakeClient()
    judge(client).grade(RESP, CASE)
    kwargs = client.messages.calls[0]
    assert kwargs["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert kwargs["tools"][0]["strict"] is True
    assert kwargs["model"] == "claude-haiku-4-5"


def test_the_schema_enumerates_exactly_the_scale() -> None:
    assert judge(scale=3).tool["input_schema"]["properties"]["score"]["enum"] == [
        1,
        2,
        3,
    ]


def test_the_prompt_carries_the_rubric_query_response_and_expected() -> None:
    client = FakeClient()
    judge(client).grade(RESP, CASE)
    prompt = client.messages.calls[0]["messages"][0]["content"]
    for fragment in (RUBRIC, CASE.query, RESP.text, "Rayleigh scattering"):
        assert fragment in prompt


def test_a_system_prompt_is_sent_only_when_given() -> None:
    plain = FakeClient()
    judge(plain).grade(RESP, CASE)
    assert "system" not in plain.messages.calls[0]

    with_system = FakeClient()
    judge(with_system, system="You are a strict grader.").grade(RESP, CASE)
    assert with_system.messages.calls[0]["system"] == "You are a strict grader."


# ─── failing loudly ──────────────────────────────────────────────────────────


def test_a_score_outside_the_scale_raises() -> None:
    client = FakeClient(messages=FakeMessages(graded(9)))
    with pytest.raises(JudgeError, match="outside 1-5"):
        judge(client).grade(RESP, CASE)


def test_no_tool_block_raises_rather_than_scoring_zero() -> None:
    """A forced tool call that produced no tool block means the request or the
    model is wrong. Scoring the case zero would look like a bad response."""
    empty = FakeClient(
        messages=FakeMessages(FakeMessage(content=[], stop_reason="end_turn"))
    )
    with pytest.raises(JudgeError, match="end_turn"):
        judge(empty).grade(RESP, CASE)


def test_a_model_is_required_with_no_default() -> None:
    with pytest.raises(JudgeError, match="no default"):
        LLMJudge(rubric=RUBRIC, model="", client=FakeClient())
    with pytest.raises(TypeError):
        LLMJudge(rubric=RUBRIC)  # type: ignore[call-arg]


def test_an_empty_rubric_raises() -> None:
    with pytest.raises(JudgeError, match="rubric"):
        LLMJudge(rubric="   ", model="claude-haiku-4-5", client=FakeClient())


def test_a_degenerate_scale_raises() -> None:
    with pytest.raises(JudgeError, match="at least 2"):
        judge(scale=1)


# ─── the cache ───────────────────────────────────────────────────────────────


def test_an_identical_regrade_costs_nothing() -> None:
    client = FakeClient()
    j = judge(client)
    j.grade(RESP, CASE)
    second = j.grade(RESP, CASE)
    assert second["cached"] is True
    assert second["score"] == 5
    assert len(client.messages.calls) == 1


def test_a_changed_response_is_a_miss() -> None:
    client = FakeClient()
    j = judge(client)
    j.grade(RESP, CASE)
    j.grade(
        TargetResponse(output="Because the sky is a big lamp.", latency_ms=42.0), CASE
    )
    assert len(client.messages.calls) == 2


def test_a_different_case_id_is_a_miss() -> None:
    client = FakeClient()
    j = judge(client)
    j.grade(RESP, CASE)
    j.grade(RESP, GoldenCase(id="q2", query=CASE.query, expected=CASE.expected))
    assert len(client.messages.calls) == 2


def test_latency_does_not_bust_the_cache() -> None:
    """Latency varies every run for a response the judge would score
    identically. Hashing it would make the cache never hit."""
    client = FakeClient()
    j = judge(client)
    j.grade(RESP, CASE)
    slower = TargetResponse(output=RESP.output, latency_ms=999.0)
    assert j.grade(slower, CASE)["cached"] is True
    assert len(client.messages.calls) == 1


def test_swapping_the_model_is_a_miss() -> None:
    """The decision this class is built around. Two judges with the same rubric
    are not interchangeable, and a shared cache would hand back the wrong
    model's score against a baseline recorded under the other one."""
    haiku = judge(model="claude-haiku-4-5")
    sonnet = judge(model="claude-sonnet-5")
    assert haiku.rubric_hash != sonnet.rubric_hash


def test_changing_the_rubric_or_scale_is_a_miss() -> None:
    assert judge().rubric_hash != judge(rubric=RUBRIC + " Be harsh.").rubric_hash
    assert judge().rubric_hash != judge(scale=10).rubric_hash


def test_the_cache_survives_the_process(tmp_path: Path) -> None:
    path = tmp_path / "judge-cache.json"
    first = FakeClient()
    judge(first, cache_path=path).grade(RESP, CASE)
    assert path.exists()

    second = FakeClient()
    reloaded = judge(second, cache_path=path)
    assert reloaded.cache_size == 1
    assert reloaded.grade(RESP, CASE)["cached"] is True
    assert second.messages.calls == []


def test_a_persisted_cache_is_not_shared_across_models(tmp_path: Path) -> None:
    """The end-to-end version of the model-in-the-key decision: the same cache
    file, a different judge model, and the grade must be re-asked."""
    path = tmp_path / "judge-cache.json"
    judge(cache_path=path, model="claude-haiku-4-5").grade(RESP, CASE)

    other = FakeClient()
    assert (
        judge(other, cache_path=path, model="claude-sonnet-5").grade(RESP, CASE)[
            "cached"
        ]
        is False
    )
    assert len(other.messages.calls) == 1
