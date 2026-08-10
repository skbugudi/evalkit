"""LLM-as-judge — a per-case metric backed by a model call.

**The model is a required field with no default and no fallback.** The judge
model is part of the eval's definition, not a runtime detail: swap Haiku for
Sonnet and the scores stop being comparable to a stored baseline, which is a
silent baseline invalidation — precisely the failure this package exists to
catch. Making it required means the choice is always recorded; folding it into
the cache key means a swap can never silently reuse the old model's scores.

Grading is a **forced tool call**, not free text: the model must return
`{score, reason}` matching a strict schema, so there is no parsing step that can
fail halfway through a paid run.

Results are cached by `(case_id, response_hash, rubric_hash)` — where the rubric
hash also covers the scale and the model, for the reason above — so re-running
an unchanged eval costs nothing.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any, Protocol, cast

from evalkit.goldens import GoldenCase
from evalkit.targets import TargetResponse

TOOL_NAME = "submit_grade"


class JudgeError(RuntimeError):
    """Raised when the judge cannot produce a grade."""


class _MessagesClient(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _AnthropicLike(Protocol):
    # A read-only property, not a settable attribute: the real Anthropic client
    # exposes `messages` as a property, and a settable Protocol member would
    # refuse to accept it.
    @property
    def messages(self) -> _MessagesClient: ...


def _sha(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode())
        digest.update(b"\x00")  # separator so ("ab","c") != ("a","bc")
    return digest.hexdigest()


def _canonical(response: TargetResponse) -> str:
    """Stable text for hashing a response.

    Only `output` is hashed — latency varies run to run and would bust the cache
    on every rerun for a response the judge would score identically.
    """
    return json.dumps(response.output, sort_keys=True, ensure_ascii=False)


class LLMJudge:
    """Score a response against a rubric. Usable as a per-case metric.

    Register it under whatever name the config refers to:

        judge = LLMJudge(rubric=RUBRIC, model="claude-haiku-4-5", scale=5)
        register_metric("helpfulness", higher_is_better=True)(judge)

    `higher_is_better` is the client's call, not this class's: a rubric scoring
    helpfulness points up, one scoring "how many unsupported claims" points down,
    and both are ordinary uses of the same machinery.
    """

    def __init__(
        self,
        rubric: str,
        model: str,
        scale: int = 5,
        *,
        client: _AnthropicLike | None = None,
        cache_path: Path | str | None = None,
        max_tokens: int = 4096,
        system: str | None = None,
    ) -> None:
        if not rubric or not rubric.strip():
            raise JudgeError("LLMJudge requires a non-empty rubric")
        if not model:
            raise JudgeError(
                "LLMJudge requires an explicit model — there is no default. "
                "The judge model is part of the eval definition: changing it "
                "invalidates any stored baseline, so it must be recorded."
            )
        if scale < 2:
            raise JudgeError(f"scale must be at least 2, got {scale}")

        self.rubric = rubric
        self.model = model
        self.scale = scale
        self.system = system
        self.max_tokens = max_tokens
        self._client = client
        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        if self._cache_path and self._cache_path.exists():
            self._cache = self._read_cache(self._cache_path)

        # Everything that changes what a grade MEANS is folded in. Two runs with
        # the same rubric but a different judge are not interchangeable, and a
        # shared cache would hand back the wrong model's score.
        #
        # `system` belongs here for exactly the same reason as `rubric`: it is
        # part of the instruction the grader was given. Leaving it out meant
        # editing the system prompt and getting the previous prompt's grades
        # back with `cached: True` and zero API calls — a silent baseline
        # invalidation, which is the failure this whole class is built to avoid.
        self.rubric_hash = _sha(rubric, str(scale), model, system or "")

    @staticmethod
    def _read_cache(path: Path) -> dict[str, dict[str, Any]]:
        """Load the cache, treating a corrupt file as an empty one.

        An unguarded `json.loads` here turned a truncated file into a crash in
        the constructor, before a single grade could be computed — and the only
        way out was deleting the cache, discarding every grade already paid for.
        Starting empty costs a re-grade; refusing to start costs the same
        re-grade plus a confusing traceback nowhere near the real problem.
        """
        try:
            loaded = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            warnings.warn(
                f"judge cache at {path} could not be read ({exc}); starting "
                f"empty. Grades will be recomputed and the file overwritten.",
                RuntimeWarning,
                stacklevel=3,
            )
            return {}
        if not isinstance(loaded, dict):
            warnings.warn(
                f"judge cache at {path} is not a JSON object; starting empty.",
                RuntimeWarning,
                stacklevel=3,
            )
            return {}
        return loaded

    # ─── the metric protocol ─────────────────────────────────────────────

    def __call__(self, response: TargetResponse, case: GoldenCase) -> float:
        return float(self.grade(response, case)["score"])

    def grade(self, response: TargetResponse, case: GoldenCase) -> dict[str, Any]:
        """Return `{"score": int, "reason": str, "cached": bool}`."""
        key = _sha(case.id, _sha(_canonical(response)), self.rubric_hash)
        if key in self._cache:
            return {**self._cache[key], "cached": True}

        verdict = self._ask(response, case)
        self._cache[key] = verdict
        self._persist()
        return {**verdict, "cached": False}

    # ─── the model call ──────────────────────────────────────────────────

    @property
    def tool(self) -> dict[str, Any]:
        """The forced tool. `strict` guarantees the input validates exactly."""
        return {
            "name": TOOL_NAME,
            "description": "Submit the grade for this response.",
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "score": {
                        "type": "integer",
                        "enum": list(range(1, self.scale + 1)),
                        "description": f"Grade from 1 (worst) to {self.scale} (best).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "One or two sentences justifying the grade.",
                    },
                },
                "required": ["score", "reason"],
                "additionalProperties": False,
            },
        }

    def _prompt(self, response: TargetResponse, case: GoldenCase) -> str:
        expected = ""
        if case.expected is not None:
            rendered = (
                ", ".join(sorted(case.expected))
                if isinstance(case.expected, set)
                else case.expected
            )
            expected = f"\n\nExpected:\n{rendered}"
        output = (
            "\n".join(response.output)
            if isinstance(response.output, list)
            else response.output
        )
        return (
            f"Rubric:\n{self.rubric}\n\n"
            f"Query:\n{case.query}{expected}\n\n"
            f"Response to grade:\n{output}\n\n"
            f"Grade the response against the rubric on a 1-{self.scale} scale."
        )

    def _resolve_client(self) -> _AnthropicLike:
        if self._client is not None:
            return self._client
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise JudgeError("the anthropic package is required for LLMJudge") from exc
        # Typed Any, not _AnthropicLike: the real SDK's `messages` is a
        # concrete `Messages` whose overloaded `create` is richer than this
        # Protocol. The Protocol documents what a test double must provide.
        client = cast("_AnthropicLike", Anthropic())
        self._client = client
        return client

    def _ask(self, response: TargetResponse, case: GoldenCase) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "tools": [self.tool],
            "tool_choice": {"type": "tool", "name": TOOL_NAME},
            "messages": [{"role": "user", "content": self._prompt(response, case)}],
        }
        if self.system:
            kwargs["system"] = self.system

        message = self._resolve_client().messages.create(**kwargs)

        for block in getattr(message, "content", []):
            if getattr(block, "type", None) == "tool_use" and block.name == TOOL_NAME:
                data = block.input
                score = int(data["score"])
                if not 1 <= score <= self.scale:
                    raise JudgeError(
                        f"case {case.id!r}: judge returned {score}, outside 1-{self.scale}"
                    )
                return {"score": score, "reason": str(data.get("reason", ""))}

        # A forced tool call that produced no tool block means the request or
        # the model is wrong. Fail loudly rather than scoring the case zero.
        raise JudgeError(
            f"case {case.id!r}: judge returned no {TOOL_NAME} tool call "
            f"(stop_reason={getattr(message, 'stop_reason', None)!r})"
        )

    def _persist(self) -> None:
        """Write the cache atomically: temp file in the same directory, then
        `os.replace`, which is atomic on POSIX and Windows.

        A plain `write_text` truncates the file and then streams into it, so a
        run killed mid-write leaves valid-looking JSON cut in half. Every grade
        in it was paid for, so the failure destroys money, not just state.
        Same-directory temp matters: `os.replace` is only atomic within a
        filesystem, and a temp dir can be on another one.
        """
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._cache, indent=2, sort_keys=True)
        fd, tmp = tempfile.mkstemp(
            dir=self._cache_path.parent,
            prefix=f".{self._cache_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._cache_path)
        except BaseException:
            # Never leave the temp behind on a failed write or a Ctrl-C.
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    @property
    def cache_size(self) -> int:
        return len(self._cache)


__all__ = ["TOOL_NAME", "JudgeError", "LLMJudge"]
