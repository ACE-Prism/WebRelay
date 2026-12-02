"""Reading and comparing the single values an answer key holds.

Every comparison is deterministic, so a verdict can be re-derived from what it
records. Wording that means the same thing but reads differently ("Not
hazardous", "non-hazardous") is not guessed at; the key lists it under
``alternatives``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

VALUE_TYPES = ("number", "percent", "money", "date", "string", "coordinate")
NUMERIC_TYPES = ("number", "percent", "money")
DEFAULT_COORDINATE_TOLERANCE_KM = 1.0

_SCALE_WORDS = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
    "mn": 1e6,
    "bn": 1e9,
    "tn": 1e12,
}
_SCALE_LETTERS = {"K": 1e3, "k": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}

_NUMBER = re.compile(
    r"(?P<sign>-)?(?:[$€£¥₹]\s?)?"
    r"(?P<digits>\d{1,3}(?:[,\u00a0\u2009\u202f]\d{3}(?!\d))+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s?(?:(?:[A-Z]{3}|US\$)\s)?(?P<word>(?i:thousand|million|billion|trillion)s?|(?i:mn|bn|tn))\b"
    r"|(?P<letter>[KkMBT])(?![A-Za-z]))?"
)

_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
            ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
            ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_MONTH = r"(?P<month>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DATE_FORMS = (
    (re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})\b"), "day"),
    (re.compile(_MONTH + r"\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<year>\d{4})\b", re.I), "day"),
    (re.compile(r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+" + _MONTH + r",?\s+(?P<year>\d{4})\b", re.I), "day"),
    (re.compile(r"\b(?P<year>\d{4}),?\s+" + _MONTH + r"\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?\b", re.I), "day"),
    (re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{1,2})\b"), "month"),
    (re.compile(_MONTH + r",?\s+(?P<year>\d{4})\b", re.I), "month"),
    (re.compile(r"\b(?P<year>[12]\d{3})\b"), "year"),
)
_PRECISION_RANK = {"year": 0, "month": 1, "day": 2}

_COORDINATE = re.compile(
    r"(?P<lat>[-+]?\d+(?:\.\d+)?)\s*°?\s*(?P<lat_h>[NSns])?\s*[,;/ ]\s*"
    r"(?P<lon>[-+]?\d+(?:\.\d+)?)\s*°?\s*(?P<lon_h>[EWew])?"
)
_DMS_HALF = (
    r"(?P<{0}_d>\d{{1,3}}(?:\.\d+)?)\s*°\s*(?:(?P<{0}_m>\d{{1,2}}(?:\.\d+)?)\s*'\s*)?"
    r"(?:(?P<{0}_s>\d{{1,2}}(?:\.\d+)?)\s*\"\s*)?(?P<{0}_h>[NSEWnsew])\b"
)
_DMS = re.compile(_DMS_HALF.format("a") + r"[\s,;/]*" + _DMS_HALF.format("b"))
_DMS_MARKS = str.maketrans({"″": '"', "”": '"', "′": "'", "’": "'", "º": "°"})


@dataclass(frozen=True)
class Number:
    """A number as written: its value and the grid its writing implies."""

    value: float
    step: float


def parse_number(text: Any, *, unit: str | None = None) -> Number | None:
    """The first number written in ``text``, with its scale applied."""

    if text is None:
        return None
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return Number(float(text), _step_of_plain(text))
    clean = unicodedata.normalize("NFKC", str(text)).replace("\u2212", "-")
    match = _NUMBER.search(clean)
    if match is None:
        return None
    return _from_match(match, unit)


_EUROPEAN = re.compile(r"(?<![\d.,])(?P<whole>\d{1,3}(?:\.\d{3})+)(?:,(?P<decimals>\d+))?(?![\d.,])")


def number_readings(text: Any, *, unit: str | None = None) -> list[Number]:
    first = parse_number(text, unit=unit)
    readings = [first] if first is not None else []
    if text is None or isinstance(text, (int, float)):
        return readings
    match = _EUROPEAN.search(unicodedata.normalize("NFKC", str(text)))
    if match is not None:
        decimals = match.group("decimals") or ""
        value = float(match.group("whole").replace(".", "") + (f".{decimals}" if decimals else ""))
        readings.append(Number(value, 10.0 ** -len(decimals) if decimals else 1.0))
    return readings


def numbers_in(text: Any, *, unit: str | None = None) -> list[Number]:
    """Every number written in ``text``, in order."""

    if text is None:
        return []
    clean = unicodedata.normalize("NFKC", str(text)).replace("\u2212", "-")
    return [_from_match(match, unit) for match in _NUMBER.finditer(clean)]


def _from_match(match: re.Match[str], unit: str | None) -> Number:
    digits = re.sub(r"[,\u00a0\u2009\u202f]", "", match.group("digits"))
    decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
    scale = 1.0
    word, letter = match.group("word"), match.group("letter")
    if word:
        word = word.lower()
        scale = _SCALE_WORDS[word if word in _SCALE_WORDS else word[:-1]]
    elif letter and not (unit and unit[:1].lower() == letter.lower()):
        scale = _SCALE_LETTERS[letter]
    value = float(digits) * scale
    if match.group("sign"):
        value = -value
    return Number(value, (10.0 ** -decimals) * scale)


def _step_of_plain(value: int | float) -> float:
    if isinstance(value, int):
        return 1.0
    try:
        exponent = Decimal(repr(value)).as_tuple().exponent
    except InvalidOperation:
        return 1.0
    return 10.0 ** exponent if isinstance(exponent, int) and exponent < 0 else 1.0


def _cell(value: float, step: float) -> int:
    scaled = abs(value) / step
    cell = math.floor(scaled + 0.5 + 1e-9)
    return -cell if value < 0 else cell


def same_number(left: Number, right: Number) -> bool:
    return _close(left.value, right.value)


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-9 * max(abs(left), abs(right), 1.0)


def _numbers_match(
    reported: Number, expected: Number, resolution: float | None, tolerance: float | None
) -> bool:
    if tolerance is not None:
        return abs(reported.value - expected.value) <= tolerance + 1e-12
    grid = resolution if resolution else expected.step
    if reported.step <= grid * (1 + 1e-9):
        return _cell(reported.value, grid) == _cell(expected.value, grid)
    displayed = _cell(expected.value, grid) * grid
    return _close(reported.value, displayed)


def parse_date(text: Any) -> tuple[str, str] | None:
    """``(ISO date, precision)`` for the first date written in ``text``."""

    if text is None:
        return None
    clean = unicodedata.normalize("NFKC", str(text))
    for pattern, precision in _DATE_FORMS:
        match = pattern.search(clean)
        if match is None:
            continue
        parts = match.groupdict()
        year = int(parts["year"])
        if precision == "year":
            return f"{year:04d}", "year"
        month_text = parts["month"]
        month = int(month_text) if month_text.isdigit() else _MONTHS[month_text.lower().rstrip(".")]
        if not 1 <= month <= 12:
            continue
        if precision == "month":
            return f"{year:04d}-{month:02d}", "month"
        day = int(parts["day"])
        if not 1 <= day <= 31:
            continue
        return f"{year:04d}-{month:02d}-{day:02d}", "day"
    return None


def _dates_match(reported: Any, expected: Any) -> bool:
    left, right = parse_date(reported), parse_date(expected)
    if left is None or right is None:
        return False
    if _PRECISION_RANK[left[1]] < _PRECISION_RANK[right[1]]:
        return False
    return left[0][: len(right[0])] == right[0]


def haversine_km(a: Sequence[float], b: Sequence[float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    inner = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(inner)))


def parse_coordinate(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    match = _COORDINATE.search(unicodedata.normalize("NFKC", str(value)).replace("\u2212", "-"))
    if match is None:
        written = dms_coordinates(value)
        return written[0] if written else None
    lat, lon = float(match.group("lat")), float(match.group("lon"))
    if (match.group("lat_h") or "").upper() == "S":
        lat = -abs(lat)
    if (match.group("lon_h") or "").upper() == "W":
        lon = -abs(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def dms_coordinates(text: Any) -> list[tuple[float, float]]:
    """Every ``(lat, lon)`` a text writes in degrees, minutes and seconds."""

    found = []
    for match in _DMS.finditer(unicodedata.normalize("NFKC", str(text).translate(_DMS_MARKS))):
        halves = {}
        for half in ("a", "b"):
            degrees = float(match.group(f"{half}_d")) + float(match.group(f"{half}_m") or 0) / 60 + float(match.group(f"{half}_s") or 0) / 3600
            hemisphere = match.group(f"{half}_h").upper()
            halves["lat" if hemisphere in "NS" else "lon"] = -degrees if hemisphere in "SW" else degrees
        if set(halves) == {"lat", "lon"} and abs(halves["lat"]) <= 90 and abs(halves["lon"]) <= 180:
            found.append((halves["lat"], halves["lon"]))
    return found


def normalize_text(text: Any) -> str:
    clean = unicodedata.normalize("NFKC", str(text)).casefold()
    clean = "".join(char for char in clean if not unicodedata.category(char).startswith("P"))
    return " ".join(clean.split())


WITHIN_SHARE = 0.6


_WORD_BREAK = re.compile(r"[^\w'\u2019]+|_")


def _words(text: Any) -> list[str]:
    folded = unicodedata.normalize("NFKC", str(text)).casefold()
    return [word for word in (letters(token) for token in _WORD_BREAK.split(folded)) if word]


def _words_within(left: Any, right: Any) -> bool:
    """Whether one text's words run unbroken inside the other's and make up most of it.
    Whole words only, so "Season 2" is not "Season 22"."""

    a, b = _words(left), _words(right)
    shorter, longer = sorted((a, b), key=lambda words: len("".join(words)))
    if not shorter or len("".join(shorter)) < 6:
        return False
    if longer[: len(shorter)] == shorter:
        return True
    if len("".join(shorter)) < WITHIN_SHARE * len("".join(longer)):
        return False
    return any(longer[start : start + len(shorter)] == shorter for start in range(len(longer) - len(shorter) + 1))


def letters(text: Any) -> str:
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", str(text)).casefold())
    return "".join(char for char in folded if char.isalnum())


def matches(
    value_type: str,
    reported: Any,
    expected: Any,
    *,
    resolution: float | None = None,
    tolerance: float | None = None,
    unit: str | None = None,
) -> bool:
    """Whether ``reported`` states ``expected`` under the field's rules."""

    if reported is None or expected is None:
        return False
    if value_type in NUMERIC_TYPES:
        return any(
            _numbers_match(left, right, resolution, tolerance)
            for left in number_readings(reported, unit=unit)
            for right in number_readings(expected, unit=unit)
        )
    if value_type == "date":
        return _dates_match(reported, expected)
    if value_type == "coordinate":
        left, right = parse_coordinate(reported), parse_coordinate(expected)
        if left is None or right is None:
            return False
        limit = tolerance if tolerance is not None else DEFAULT_COORDINATE_TOLERANCE_KM
        return haversine_km(left, right) <= limit
    if value_type == "string":
        if normalize_text(reported) == normalize_text(expected) or bool(letters(expected)) and letters(reported) == letters(expected):
            return True
        return _words_within(reported, expected)
    raise ValueError(f"unknown value_type {value_type!r}")


def matches_any(value_type: str, reported: Any, candidates: Sequence[Any], **rules: Any) -> bool:
    return any(
        matches(value_type, reported, candidate, **rules)
        for candidate in candidates
        if candidate is not None
    )
