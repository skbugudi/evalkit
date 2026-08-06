"""Golden sets — the cases a target is evaluated against.

`expected` is deliberately a union: retrieval evals want a set of relevant ids,
text evals want an expected string, and some cases (latency-only, or anything
scored by an LLM judge against a rubric) have no expected value at all.

Loading is fail-loud. A golden file with a duplicate id, a missing id, or a
missing query raises at load time rather than producing a run whose numbers
quietly mean something other than you think.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from evalkit.registry import get_loader, register_loader


class GoldenError(ValueError):
    """Raised when a golden file is malformed."""


@dataclass(frozen=True)
class GoldenCase:
    id: str
    query: str
    expected: set[str] | str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    @property
    def relevant(self) -> set[str]:
        """`expected` as a set of ids, for retrieval metrics.

        Raises if this case carries text or nothing — a retrieval metric run
        against a text golden is a configuration error, not a zero.
        """
        if isinstance(self.expected, set):
            return self.expected
        raise GoldenError(
            f"case {self.id!r}: expected a set of relevant ids for a retrieval "
            f"metric, got {type(self.expected).__name__}"
        )


class GoldenSet:
    """An ordered, id-unique collection of GoldenCase."""

    def __init__(self, cases: Sequence[GoldenCase], source: Path | None = None) -> None:
        # A file that loads to zero cases is a configuration error essentially
        # every time — wrong path, truncated file, wrong CSV dialect. An empty
        # set built in code is fine; one read from disk is not.
        if source is not None and not cases:
            raise GoldenError(
                f"{source}: loaded 0 cases. Check the path and format — an empty "
                f"golden set would score every metric against nothing."
            )
        seen: dict[str, int] = {}
        for i, case in enumerate(cases):
            if case.id in seen:
                raise GoldenError(
                    f"duplicate case id {case.id!r} at positions {seen[case.id]} and {i}"
                    + (f" in {source}" if source else "")
                )
            seen[case.id] = i
        self._cases = list(cases)
        self._by_id = {c.id: c for c in self._cases}
        self.source = source

    def __iter__(self) -> Iterator[GoldenCase]:
        return iter(self._cases)

    def __len__(self) -> int:
        return len(self._cases)

    def __repr__(self) -> str:
        where = f" from {self.source}" if self.source else ""
        return f"<GoldenSet {len(self._cases)} cases{where}>"

    def get(self, case_id: str) -> GoldenCase:
        if case_id not in self._by_id:
            raise KeyError(f"no case with id {case_id!r} in this golden set")
        return self._by_id[case_id]

    @property
    def ids(self) -> list[str]:
        return [c.id for c in self._cases]


def _coerce_expected(value: Any, case_id: str) -> set[str] | str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if not all(isinstance(v, str) for v in items):
            raise GoldenError(f"case {case_id!r}: expected ids must all be strings")
        return set(items)
    raise GoldenError(
        f"case {case_id!r}: `expected` must be a list of ids, a string, or null; "
        f"got {type(value).__name__}"
    )


def _case_from_mapping(row: dict[str, Any], where: str) -> GoldenCase:
    if not isinstance(row, dict):
        raise GoldenError(
            f"{where}: each case must be a mapping, got {type(row).__name__}"
        )
    # `is None`/blank rather than truthiness: an id of 0 is legitimate, and
    # rejecting it as "missing" would name the wrong problem.
    missing = [
        k for k in ("id", "query") if row.get(k) is None or str(row[k]).strip() == ""
    ]
    if missing:
        raise GoldenError(
            f"{where}: case is missing required field(s): {', '.join(missing)}"
        )
    known = {"id", "query", "expected", "context"}
    context = dict(row.get("context") or {})
    # Anything not part of the schema is preserved as context rather than
    # dropped, so a golden file can carry per-case data the target needs.
    for key, value in row.items():
        if key in known:
            continue
        if key is None:
            # csv.DictReader parks surplus columns under a None restkey, and a
            # None dict key breaks JSON serialisation of the run artifact.
            raise GoldenError(
                f"{where}: row has more columns than headers (surplus: {value!r})"
            )
        if key in context:
            raise GoldenError(
                f"{where}: {key!r} appears both as a top-level field and inside "
                f"`context`; remove one so the precedence is unambiguous"
            )
        context[key] = value
    return GoldenCase(
        id=str(row["id"]),
        query=str(row["query"]),
        expected=_coerce_expected(row.get("expected"), str(row["id"])),
        context=context,
    )


@register_loader("jsonl")
def load_jsonl(path: Path) -> GoldenSet:
    cases: list[GoldenCase] = []
    with open(path) as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GoldenError(f"{path}:{lineno}: invalid JSON — {exc}") from exc
            cases.append(_case_from_mapping(row, f"{path}:{lineno}"))
    return GoldenSet(cases, source=path)


@register_loader("yaml")
def load_yaml(path: Path) -> GoldenSet:
    with open(path) as f:
        data = yaml.safe_load(f)
    rows = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise GoldenError(
            f"{path}: expected a list of cases, or a mapping with a 'cases' key"
        )
    return GoldenSet([_case_from_mapping(r, str(path)) for r in rows], source=path)


@register_loader("csv")
def load_csv(path: Path) -> GoldenSet:
    """CSV cannot express nesting, so `expected` is a pipe-separated id list."""
    cases: list[GoldenCase] = []
    with open(path, newline="") as f:
        for lineno, row in enumerate(csv.DictReader(f), start=2):
            raw: dict[str, Any] = dict(row)
            expected = row.get("expected")
            raw["expected"] = (
                [p.strip() for p in expected.split("|") if p.strip()]
                if expected
                else None
            )
            cases.append(_case_from_mapping(raw, f"{path}:{lineno}"))
    return GoldenSet(cases, source=path)


_SUFFIX_LOADERS = {".jsonl": "jsonl", ".yaml": "yaml", ".yml": "yaml", ".csv": "csv"}


def load_goldens(path: Path | str, loader: str | None = None) -> GoldenSet:
    """Load a golden set, inferring the loader from the suffix if not named."""
    path = Path(path)
    if not path.exists():
        raise GoldenError(f"golden file not found: {path}")
    name = loader or _SUFFIX_LOADERS.get(path.suffix.lower())
    if name is None:
        raise GoldenError(
            f"cannot infer a loader for {path.suffix!r}; pass loader= explicitly "
            f"(known suffixes: {', '.join(sorted(_SUFFIX_LOADERS))})"
        )
    return get_loader(name)(path)


__all__ = [
    "GoldenCase",
    "GoldenError",
    "GoldenSet",
    "load_csv",
    "load_goldens",
    "load_jsonl",
    "load_yaml",
]
