"""Turn per-requirement verdicts into a score.

A requirement's default weight is the number of independent facts it certifies: one for most,
and N for a requirement that ranges over N named things, which also earns the fraction of
them that were verified. A case may override any weight through ``rubric_weights``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urlsplit

BREADTH = "breadth"
CAUSAL = "causal"
ARTIFACT = "artifact"
ANTI_BYPASS = "anti_bypass"
PROCESS = "process"
OTHER = "other"

_BREADTH = re.compile(r"all (\d+) of the things the task ranges over", re.I)
_CAUSAL = re.compile(
    r"derived from .*as it was read at|not from a value the run already had", re.I
)
_ARTIFACT = re.compile(
    r"actually produced by the site|the rendered file saved", re.I
)
_ANTI_BYPASS = re.compile(r"search snippet|third-party mirror", re.I)
_PROCESS = re.compile(
    r"shows the intermediate state|not only the finished artifact", re.I
)

_STOPWORDS = frozenset(
    "the a an of and or in on at for to from with by is are as it its".split()
)
_MIN_TOKEN_CHARS = 3


def classify(clause: str) -> tuple[str, int | None]:
    """The kind of requirement, and how many things it ranges over."""

    text = str(clause)
    breadth = _BREADTH.search(text)
    if breadth:
        return BREADTH, int(breadth.group(1))
    for kind, pattern in (
        (CAUSAL, _CAUSAL),
        (ARTIFACT, _ARTIFACT),
        (ANTI_BYPASS, _ANTI_BYPASS),
        (PROCESS, _PROCESS),
    ):
        if pattern.search(text):
            return kind, None
    return OTHER, None


def substance_of(clauses: Sequence[Mapping[str, Any]], *, cap: bool = True) -> float | None:
    """The earned share of every requirement except breadth.

    None when there is no weighted requirement besides breadth, so a task with
    nothing substantive to grade is left out of a mean rather than counted as 0.

    ``cap=False`` scores each requirement on its own verdict, without the
    breadth fraction a causal requirement inherits as its cap. Under an answer
    key the cap lets breadth decide success after all: when the things share
    one page, "each read on its own page" cannot be met, and every causal
    requirement is held below 1 however right the values are.
    """

    rest = [clause for clause in clauses if clause.get("kind") != BREADTH]
    weight = sum(float(clause.get("weight") or 0) for clause in rest)
    if not weight:
        return None
    if cap:
        return sum(float(clause.get("earned") or 0) for clause in rest) / weight
    return sum(_uncapped(clause) for clause in rest) / weight


def _uncapped(clause: Mapping[str, Any]) -> float:
    if clause.get("raw") is None:
        return float(clause.get("earned") or 0)
    return float(clause.get("weight") or 0) * min(float(clause["raw"]), 1.0)


def _normalise(text: str) -> str:
    folded = unicodedata.normalize("NFKD", str(text)).casefold()
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


def _entity_key(name: str) -> list[str]:
    """The tokens that identify this entity, without its qualifiers.

    Entities are written as the rubric wrote them -- "Anaheim, California",
    "3GPP TS 23.501 (System architecture for the 5G System)", "Berlin, Germany
    (postal code 10115)". What follows the first comma or bracket disambiguates
    the name for a reader; the page itself is usually named only by the head.
    Almanac serves "Anaheim, California" at ``/planting-calendar/CA/Anaheim``,
    so requiring every token would find nothing.

    Matching therefore uses the head only, which is a weaker test, and
    ``_specific_enough`` is what keeps it from becoming a meaningless one.
    """

    head = re.split(r"[,(]", str(name), maxsplit=1)[0]
    return [
        token
        for token in _normalise(head).split()
        if token not in _STOPWORDS and len(token) >= _MIN_TOKEN_CHARS
    ]


def _specific_enough(tokens: Sequence[str]) -> bool:
    """Whether a head is distinctive enough to credit a page on its own.

    A single short token is the failure mode worth guarding: an entity called
    "Corona" would otherwise be credited by any URL containing that substring.
    Two tokens, or one long one, is a match that is unlikely by accident.
    """

    if not tokens:
        return False
    return len(tokens) >= 2 or len(tokens[0]) >= 5


def _page_identifiers(
    observations: Sequence[Mapping[str, Any]], messages: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Every page the run identifiably opened.

    Only the URL and the title are read -- never page or tool-result text. The
    requirement says a thing must be read *on its own page* and that a listing
    naming several of them does not count, and body text is precisely what would
    credit that listing.
    """

    identifiers: list[str] = []
    for observation in observations:
        url = str(observation.get("url") or "")
        identifiers.append(
            _normalise(
                f"{unquote(urlsplit(url).path).replace('+', ' ')} "
                f"{observation.get('title') or ''}"
            )
        )
    for message in messages:
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            arguments = (call.get("function") or {}).get("arguments")
            text = (
                arguments
                if isinstance(arguments, str)
                else __import__("json").dumps(arguments, ensure_ascii=False)
            )
            for url in re.findall(r"https?://[^\s\"'\\,\[\]}]+", text or ""):
                identifiers.append(
                    _normalise(unquote(urlsplit(url).path).replace("+", " "))
                )
    return [identifier for identifier in identifiers if identifier]


def entities_read(
    ranges_over: Sequence[str],
    observations: Sequence[Mapping[str, Any]] = (),
    messages: Sequence[Mapping[str, Any]] = (),
) -> tuple[int, list[str]]:
    """How many named things were opened on a page of their own."""

    if not ranges_over:
        return 0, []
    pages = _page_identifiers(observations, messages)
    missed: list[str] = []
    seen = 0
    for name in ranges_over:
        tokens = _entity_key(name)
        if not _specific_enough(tokens):
            seen += 1
            continue
        if any(all(token in page for token in tokens) for page in pages):
            seen += 1
        else:
            missed.append(str(name))
    return seen, missed


@dataclass(frozen=True, slots=True)
class ClauseScore:
    """One requirement's contribution, with the arithmetic left visible."""

    index: int
    clause: str
    kind: str
    weight: float
    raw: float
    upstream_cap: float
    observed: int | None = None
    expected: int | None = None
    missed: tuple[str, ...] = ()

    @property
    def earned(self) -> float:
        return self.weight * min(self.raw, self.upstream_cap)

    def as_dict(self) -> dict[str, Any]:
        row = {
            "index": self.index,
            "kind": self.kind,
            "weight": self.weight,
            "raw": round(self.raw, 4),
            "upstream_cap": round(self.upstream_cap, 4),
            "earned": round(self.earned, 4),
            "clause": self.clause,
        }
        if self.expected is not None:
            row["observed"] = self.observed
            row["expected"] = self.expected
            if self.missed:
                row["pages_never_opened"] = list(self.missed)
        return row


@dataclass(frozen=True, slots=True)
class RubricScore:
    """A task's process score, and how it was arrived at."""

    clauses: tuple[ClauseScore, ...] = ()
    flat_coverage: float | None = None
    uninformative: tuple[int, ...] = field(default=())

    @property
    def score(self) -> float | None:
        available = sum(clause.weight for clause in self.clauses)
        if not available:
            return None
        return sum(clause.earned for clause in self.clauses) / available

    @property
    def perfect(self) -> bool:
        return bool(self.clauses) and all(
            clause.earned >= clause.weight for clause in self.clauses
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4) if self.score is not None else None,
            "flat_coverage": (
                round(self.flat_coverage, 4) if self.flat_coverage is not None else None
            ),
            "perfect": self.perfect,
            "clauses": [clause.as_dict() for clause in self.clauses],
        }


def score_rubric(
    rubric: Sequence[str],
    satisfied: Sequence[bool | None],
    *,
    ranges_over: Sequence[str] = (),
    observations: Sequence[Mapping[str, Any]] = (),
    messages: Sequence[Mapping[str, Any]] = (),
    verified_counts: Mapping[int, int] | None = None,
    weights: Mapping[str, float] | None = None,
) -> RubricScore:
    """``satisfied`` is the panel's per-requirement majority, positionally aligned
    with ``rubric``. ``None`` means nobody ruled on it, which is scored as
    unsatisfied for the same reason the panel does: silence is not credit.

    Two things change the arithmetic. A breadth requirement is re-scored as the
    fraction of its named things the panel verified, when ``verified_counts``
    supplies that number; otherwise it keeps the panel's binary verdict. And a
    causal requirement is capped by the breadth fraction, since a value derived
    from sources that were never established is not grounded in them.
    """

    weight_table = dict(weights or {})
    counts = dict(verified_counts or {})
    scores: list[ClauseScore] = []
    breadth_fraction = 1.0

    prepared: list[tuple[int, str, str, int | None, float]] = []
    for index, clause in enumerate(rubric):
        kind, count = classify(clause)
        verdict = satisfied[index] if index < len(satisfied) else None
        prepared.append((index, str(clause), kind, count, 1.0 if verdict else 0.0))

    for index, _clause, kind, count, raw in prepared:
        if kind == BREADTH and count and index in counts:
            breadth_fraction = min(counts[index] / count, 1.0)
        elif kind == BREADTH:
            breadth_fraction = raw

    for index, clause, kind, count, raw in prepared:
        default_weight = float(count) if kind == BREADTH and count else 1.0
        weight = float(weight_table.get(kind, default_weight))
        observed = expected = None
        missed: tuple[str, ...] = ()
        cap = 1.0
        if kind == BREADTH and count:
            raw = breadth_fraction
            expected = count
            observed = counts.get(index)
            if ranges_over:
                _, never_opened = entities_read(ranges_over, observations, messages)
                missed = tuple(never_opened)
        elif kind == CAUSAL:
            cap = breadth_fraction
        scores.append(
            ClauseScore(
                index=index,
                clause=clause,
                kind=kind,
                weight=weight,
                raw=raw,
                upstream_cap=cap,
                observed=observed,
                expected=expected,
                missed=missed,
            )
        )

    ruled = [value for value in satisfied[: len(rubric)] if value is not None]
    flat = sum(bool(value) for value in ruled) / len(ruled) if ruled else None
    return RubricScore(clauses=tuple(scores), flat_coverage=flat)


ARTIFACT_STEPS = (
    ("produced_anything", 0.25),
    ("right_type", 0.25),
    ("right_identity", 0.25),
    ("gate_passed", 0.25),
)


def score_artifact(coverage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Grade the artifact gate without softening it.

    The binary gate stays the one that decides success -- a file that was asked
    for and not delivered means the task was not done, and partial credit must
    not paper over that. What this adds is resolution for the report: a run that
    downloaded the right kind of file but the wrong release stopped somewhere
    very different from one that produced nothing, and both currently read as a
    single ``false``.
    """

    if not coverage or coverage.get("expected_artifact_match") is None:
        return {"required": False, "score": None, "passed": None}

    produced = list(coverage.get("produced_artifacts") or [])
    binding_declared = bool(coverage.get("artifact_binding_patterns"))
    binding_match = coverage.get("artifact_binding_match")
    passed = coverage.get("expected_artifact_match") is True
    reached = {
        "produced_anything": bool(produced),
        "right_type": bool(coverage.get("expected_artifact_ext_match")),
        "right_identity": (not binding_declared) or binding_match is True,
        "gate_passed": passed,
    }
    score = 0.0
    for name, value in ARTIFACT_STEPS:
        if not reached[name]:
            break
        score += value
    return {
        "required": True,
        "score": round(score, 6),
        "passed": passed,
        "reached": reached,
        "produced_exts": coverage.get("produced_artifact_exts"),
        "missing_types": coverage.get("missing_artifact_types"),
    }
