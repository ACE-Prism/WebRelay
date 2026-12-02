"""A judge's rulings on a task's requirements: reading them out of its reply, and holding them."""

from __future__ import annotations

import json
from typing import Any
from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RubricVerdict(StrictModel):
    """One requirement, ruled on."""

    index: int
    satisfied: bool = False
    reason: str = ""


class RubricModelVerdict(StrictModel):
    """What one model said about every requirement."""

    model: str
    rubrics: tuple[RubricVerdict, ...] = ()
    error: str | None = None


class RubricReview(StrictModel):
    schema_version: str = "rubric-review/v1"
    episode_id: str
    task_id: str
    family_id: str = ""
    rubrics: tuple[str, ...] = ()
    evidence_sha256: str = ""
    verdicts: tuple[RubricModelVerdict, ...] = ()

    @property
    def has_quorum(self) -> bool:
        """Whether enough of the panel answered for a majority to mean anything.

        A single-model panel still has quorum with its one answer -- that
        configuration is a single point by construction, and saying so is the
        caller's decision to make.
        """

        answered = sum(1 for verdict in self.verdicts if verdict.error is None)
        return bool(self.verdicts) and answered * 2 > len(self.verdicts)

    @property
    def split_by_a_short_panel(self) -> tuple[int, ...]:
        """Requirements refused only because the panel came back even.

        Reported rather than resolved. Breaking the tie either way would be
        inventing a verdict; what these indices are for is knowing which rows
        deserve the panel again before their result is believed.
        """

        answered = [verdict for verdict in self.verdicts if verdict.error is None]
        if not answered or len(answered) % 2:
            return ()
        split: list[int] = []
        for index in range(len(self.rubrics)):
            votes = [
                rubric.satisfied
                for verdict in answered
                for rubric in verdict.rubrics
                if rubric.index == index
            ]
            if len(votes) == len(answered) and sum(votes) * 2 == len(votes):
                split.append(index)
        return tuple(split)

    @property
    def reviewers_lost(self) -> tuple[str, ...]:
        """Panel models that answered with an error instead of a verdict."""

        return tuple(
            str(verdict.model)
            for verdict in self.verdicts
            if verdict.error is not None
        )

    def _satisfied_by_majority(self) -> tuple[bool, ...]:
        """Per requirement, whether the models that answered mostly said yes."""

        if not self.has_quorum:
            return ()
        answered = [verdict for verdict in self.verdicts if verdict.error is None]
        if not answered:
            return ()
        outcome: list[bool] = []
        for index in range(len(self.rubrics)):
            votes = [
                rubric.satisfied
                for verdict in answered
                for rubric in verdict.rubrics
                if rubric.index == index
            ]
            outcome.append(bool(votes) and sum(votes) * 2 > len(votes))
        return tuple(outcome)

    @property
    def coverage(self) -> float | None:
        """Satisfied fraction, or None when no model answered."""

        satisfied = self._satisfied_by_majority()
        if not satisfied:
            return None
        return sum(satisfied) / len(satisfied)

    @property
    def perfect(self) -> bool:
        satisfied = self._satisfied_by_majority()
        return bool(satisfied) and all(satisfied)

    @property
    def unmet(self) -> tuple[str, ...]:
        """The requirements that were not met, in the words they were written in."""

        satisfied = self._satisfied_by_majority()
        return tuple(
            rubric
            for index, rubric in enumerate(self.rubrics)
            if index < len(satisfied) and not satisfied[index]
        )


def _rows_from(reply: str) -> list[Any]:
    """The verdict objects, however the model chose to wrap them.

    A fenced list is not the same failure and never was - the fence sits
    before the bracket, so scanning for it worked. Both are handled here so
    the next wrapper does not need a third code path.
    """

    start = reply.find("[")
    if start >= 0:
        try:
            rows, _ = json.JSONDecoder().raw_decode(reply[start:])
        except ValueError:
            rows = None
        if isinstance(rows, list) and any(
            isinstance(row, dict) and "index" in row for row in rows
        ):
            return rows

    decoder = json.JSONDecoder()
    rows: list[Any] = []
    index = 0
    while index < len(reply):
        brace = reply.find("{", index)
        if brace < 0:
            break
        try:
            row, end = decoder.raw_decode(reply[brace:])
        except ValueError:
            index = brace + 1
            continue
        rows.append(row)
        index = brace + end
    if not rows:
        raise ValueError("reviewer returned no JSON list")
    return _unwrapped(rows)


def _unwrapped(rows: list[Any]) -> list[Any]:
    """The rulings, out of whatever object a reviewer nested them in."""

    if len(rows) != 1 or not isinstance(rows[0], dict):
        return rows
    values = [value for value in rows[0].values() if isinstance(value, list)]
    if len(values) == 1 and len(rows[0]) == 1:
        return values[0]
    return rows


def _parse(reply: str, count: int) -> tuple[RubricVerdict, ...]:
    rows = _rows_from(reply)
    by_index = {
        int(row["index"]): row
        for row in rows
        if isinstance(row, dict) and str(row.get("index", "")).lstrip("-").isdigit()
    }
    missing = [index for index in range(count) if index not in by_index]
    if missing:
        raise ValueError(f"reviewer did not rule on requirements {missing}")
    return tuple(
        RubricVerdict(
            index=index,
            satisfied=bool(by_index[index].get("satisfied")),
            reason=str(by_index[index].get("reason") or ""),
        )
        for index in range(count)
    )
