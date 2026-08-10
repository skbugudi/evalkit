"""Judge cache correctness: what invalidates it, and surviving a killed write.

Both cases here destroy money rather than just state — a stale hit returns a
grade that was paid for under different instructions, and a corrupt file used to
strand every grade already bought.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from evalkit.goldens import GoldenCase
from evalkit.metrics.judge import LLMJudge
from evalkit.targets import TargetResponse


class FakeClient:
    """Counts calls so a cache hit is observable without touching the network."""

    def __init__(self, score: int = 3) -> None:
        self.calls = 0
        self.score = score

    class _Messages:
        def __init__(self, outer: FakeClient) -> None:
            self.outer = outer

        def create(self, **kw: Any) -> Any:
            self.outer.calls += 1
            block = SimpleNamespace(
                type="tool_use",
                name="submit_grade",
                input={"score": self.outer.score, "reason": "fine"},
            )
            return SimpleNamespace(stop_reason="tool_use", content=[block])

    @property
    def messages(self) -> Any:
        return FakeClient._Messages(self)


def judge(client: FakeClient, **kw: Any) -> LLMJudge:
    base: dict[str, Any] = {
        "rubric": "is it good",
        "model": "claude-haiku-4-5-20251001",
        "client": client,
    }
    base.update(kw)
    return LLMJudge(**base)


CASE = GoldenCase(id="c1", query="q", expected={"a"})
RESPONSE = TargetResponse(output=["a"], latency_ms=1.0)


def test_same_inputs_hit_the_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "cache.json"
    c = FakeClient()
    assert judge(c, cache_path=p).grade(RESPONSE, CASE)["cached"] is False
    assert judge(c, cache_path=p).grade(RESPONSE, CASE)["cached"] is True
    assert c.calls == 1


def test_changing_the_system_prompt_invalidates_the_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """THE BUG: `system` was absent from the key, so editing the grader's
    instructions silently returned the previous prompt's grades."""
    p = tmp_path / "cache.json"
    c = FakeClient()
    judge(c, cache_path=p, system="be strict").grade(RESPONSE, CASE)
    out = judge(c, cache_path=p, system="be lenient").grade(RESPONSE, CASE)
    assert out["cached"] is False, "different system prompt must not reuse a grade"
    assert c.calls == 2


def test_changing_the_model_invalidates_the_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "cache.json"
    c = FakeClient()
    judge(c, cache_path=p).grade(RESPONSE, CASE)
    out = judge(c, cache_path=p, model="claude-sonnet-5").grade(RESPONSE, CASE)
    assert out["cached"] is False
    assert c.calls == 2


def test_adding_a_system_prompt_where_there_was_none_invalidates(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "cache.json"
    c = FakeClient()
    judge(c, cache_path=p).grade(RESPONSE, CASE)
    out = judge(c, cache_path=p, system="be strict").grade(RESPONSE, CASE)
    assert out["cached"] is False
    assert c.calls == 2


def test_a_truncated_cache_file_does_not_prevent_grading(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """THE OTHER BUG: an unguarded json.loads crashed in the constructor, so a
    run killed mid-write made every later LLMJudge(...) die before grading."""
    p = tmp_path / "cache.json"
    p.write_text('{"abc": {"score": 3, "reas')  # killed mid-write
    c = FakeClient()
    with pytest.warns(RuntimeWarning, match="could not be read"):
        j = judge(c, cache_path=p)
    assert j.grade(RESPONSE, CASE)["score"] == 3
    assert c.calls == 1


def test_a_cache_file_that_is_not_an_object_is_ignored(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "cache.json"
    p.write_text("[1, 2, 3]")
    with pytest.warns(RuntimeWarning, match="not a JSON object"):
        j = judge(FakeClient(), cache_path=p)
    assert j.cache_size == 0


def test_persist_is_atomic_and_leaves_no_temp_files(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "cache.json"
    judge(FakeClient(), cache_path=p).grade(RESPONSE, CASE)
    assert json.loads(p.read_text()), "cache must be valid JSON after a write"
    strays = [f.name for f in tmp_path.iterdir() if f.name != "cache.json"]
    assert strays == [], f"temp files left behind: {strays}"


def test_cache_survives_a_round_trip_through_disk(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "nested" / "cache.json"
    c = FakeClient()
    judge(c, cache_path=p).grade(RESPONSE, CASE)
    assert judge(c, cache_path=p).cache_size == 1
