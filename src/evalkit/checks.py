"""Checks — the declarative gate conditions, and their config loader.

A check says one of exactly two things:

- **A fixed threshold.** `recall@10 >= 0.60`. Absolute, judged against nothing
  else. Use it for the floors a system must never fall below.
- **A comparison against the stored baseline.** `no_significant_regression` on
  `ndcg@10` at alpha 0.05. Relative, judged by `paired_bootstrap`, and the only
  honest way to say "this change did not make things worse" — a raw drop of
  0.004 on 50 queries is noise, and a threshold check cannot tell you that.

**Never both, never neither.** Both would leave two verdicts for one check with
no rule for combining them. Neither is worse: a check with no condition is a
line in a config file that gates nothing while reading as coverage, which is the
single failure this package exists to prevent.

Metric names are *not* resolved here. A config may legitimately name a metric
the client registers at import time later; failing at load would be a false
failure. `gate.py` resolves, and the registry's unknown-name error already lists
everything registered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

# Comparison *semantics* live in the gate, not here: this module only validates
# that an operator is one the gate knows how to apply.
OPS: frozenset[str] = frozenset({"<=", ">=", "=="})
VS_BASELINE_MODES: frozenset[str] = frozenset({"no_significant_regression"})
LEVELS: frozenset[str] = frozenset({"block", "warn"})


class CheckError(ValueError):
    """Raised when a check is malformed or a checks file cannot be loaded."""


@dataclass(frozen=True)
class CheckSpec:
    """One gate condition.

    `op`/`threshold`/`vs_baseline` are required arguments with no defaults, so
    every construction site states which of the two modes it is in — including
    the one it is *not* in, explicitly as `None`. Defaulting them would make the
    "neither" case constructible by omission, which is exactly the mistake this
    type is here to make impossible.
    """

    id: str
    metric: str
    op: str | None  # "<=" ">=" "=="
    threshold: float | None
    vs_baseline: str | None  # "no_significant_regression"
    alpha: float = 0.05
    level: str = "block"  # "block" | "warn"

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise CheckError("a check needs a non-empty id")
        if not self.metric or not self.metric.strip():
            raise CheckError(f"check {self.id!r}: needs a non-empty metric name")

        declares_threshold = self.op is not None or self.threshold is not None
        declares_baseline = self.vs_baseline is not None

        if declares_threshold and declares_baseline:
            raise CheckError(
                f"check {self.id!r}: declares either a threshold (op + threshold) "
                f"or a baseline comparison (vs_baseline) — not both. Two conditions "
                f"in one check leaves no rule for combining their verdicts; write "
                f"two checks."
            )
        if not declares_threshold and not declares_baseline:
            raise CheckError(
                f"check {self.id!r}: declares either a threshold (op + threshold) "
                f"or a baseline comparison (vs_baseline) — this declares neither, "
                f"so it would gate nothing while reading as coverage."
            )

        if declares_threshold:
            if self.op is None:
                raise CheckError(
                    f"check {self.id!r}: has a threshold but no op — one of "
                    f"{', '.join(sorted(OPS))}"
                )
            if self.threshold is None:
                raise CheckError(
                    f"check {self.id!r}: has op {self.op!r} but no threshold to "
                    f"compare against"
                )
            if self.op not in OPS:
                raise CheckError(
                    f"check {self.id!r}: unknown op {self.op!r}. "
                    f"Valid: {', '.join(sorted(OPS))}"
                )
            if not math.isfinite(self.threshold):
                # NaN compares False against everything, so a NaN threshold is a
                # check that can never fail and never says why.
                raise CheckError(
                    f"check {self.id!r}: threshold must be a finite number, got "
                    f"{self.threshold!r}"
                )

        if declares_baseline and self.vs_baseline not in VS_BASELINE_MODES:
            raise CheckError(
                f"check {self.id!r}: unknown vs_baseline mode {self.vs_baseline!r}. "
                f"Valid: {', '.join(sorted(VS_BASELINE_MODES))}"
            )

        if not 0.0 < self.alpha < 1.0:
            raise CheckError(
                f"check {self.id!r}: alpha must be strictly between 0 and 1, got "
                f"{self.alpha!r}"
            )
        if self.level not in LEVELS:
            raise CheckError(
                f"check {self.id!r}: unknown level {self.level!r}. "
                f"Valid: {', '.join(sorted(LEVELS))}"
            )

    @property
    def is_threshold(self) -> bool:
        return self.op is not None

    @property
    def is_baseline(self) -> bool:
        return self.vs_baseline is not None

    @property
    def blocking(self) -> bool:
        """A blocking check fails the gate; a warn check only reports."""
        return self.level == "block"

    def describe(self) -> str:
        """One line, for gate output and failure messages."""
        condition = (
            f"{self.metric} {self.op} {self.threshold:g}"
            if self.is_threshold and self.threshold is not None
            else f"{self.metric} {self.vs_baseline} (alpha={self.alpha:g})"
        )
        return f"{self.id}: {condition} [{self.level}]"


class _CheckModel(BaseModel):
    """The file's shape. `extra='forbid'` because a typo'd key that loads
    silently produces a check that gates something other than what was written —
    the same class of failure as declaring no condition at all."""

    model_config = ConfigDict(extra="forbid")

    id: str
    metric: str
    op: str | None = None
    threshold: float | None = None
    vs_baseline: str | None = None
    alpha: float = 0.05
    level: str = "block"


def _format(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors()
    )


def _spec_from_row(row: Any, where: str) -> CheckSpec:
    try:
        model = _CheckModel.model_validate(row)
    except ValidationError as exc:
        ident = row.get("id") if isinstance(row, dict) else None
        named = f" (check {ident!r})" if ident else ""
        raise CheckError(f"{where}{named}: {_format(exc)}") from exc

    # `alpha` is only consulted by a baseline comparison. Silently ignoring it on
    # a threshold check would discard a number the author deliberately wrote.
    if "alpha" in model.model_fields_set and model.vs_baseline is None:
        raise CheckError(
            f"{where} (check {model.id!r}): alpha applies only to a vs_baseline "
            f"check — a threshold check has no significance test to set it on."
        )

    try:
        return CheckSpec(
            id=model.id,
            metric=model.metric,
            op=model.op,
            threshold=model.threshold,
            vs_baseline=model.vs_baseline,
            alpha=model.alpha,
            level=model.level,
        )
    except CheckError as exc:
        raise CheckError(f"{where}: {exc}") from exc


def load_checks(path: Path | str) -> list[CheckSpec]:
    """Load a checks file: a `checks:` mapping key, or a bare list of checks."""
    path = Path(path)
    if not path.exists():
        raise CheckError(f"checks file not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    rows = data.get("checks") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise CheckError(
            f"{path}: expected a list of checks, or a mapping with a 'checks' key"
        )
    if not rows:
        # Same reasoning as GoldenSet: a file that loads to nothing is a wrong
        # path or a truncated write essentially every time, and an empty gate
        # passes everything.
        raise CheckError(
            f"{path}: loaded 0 checks. An empty gate passes every run — check "
            f"the path and the file contents."
        )

    specs: list[CheckSpec] = []
    seen: dict[str, int] = {}
    for i, row in enumerate(rows):
        spec = _spec_from_row(row, f"{path}[{i}]")
        if spec.id in seen:
            raise CheckError(
                f"{path}: duplicate check id {spec.id!r} at positions "
                f"{seen[spec.id]} and {i}"
            )
        seen[spec.id] = i
        specs.append(spec)
    return specs


__all__ = [
    "LEVELS",
    "OPS",
    "VS_BASELINE_MODES",
    "CheckError",
    "CheckSpec",
    "load_checks",
]
