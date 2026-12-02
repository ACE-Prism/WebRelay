"""What a judge is given, and the one method it has."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

JsonObject = Mapping[str, Any]
JudgeResult = JsonObject


@dataclass(frozen=True, slots=True)
class JudgeInput:
    """Runner-independent facts available to every Judge."""

    case: JsonObject
    attempt: JsonObject
    artifacts: tuple[JsonObject, ...] = ()
    output_root: Path | None = None
    missing_evidence: tuple[str, ...] = ()


@runtime_checkable
class Judge(Protocol):
    async def evaluate(self, judge_input: JudgeInput) -> JudgeResult: ...
