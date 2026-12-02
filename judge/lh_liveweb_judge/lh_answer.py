"""The long-horizon answer layer: were the values a run delivered right?

The process layer asks how the work was done, and cannot see a run that opened
every page correctly and then wrote a number down wrong. This layer can. Each
task's key lists the things it ranges over and, per thing, the value the run had
to report.

Grading never visits the target sites. A value that moves -- a rating, a count
-- is right when it matches what the named site showed the run at the time, as
the run's own trajectory records it. A value that does not move is right when
it matches the key, or what the site showed the run. Either way the evidence a
judge model points to in the trajectory is checked by code before it counts:
the quoted text has to be in what that step returned, on the named site, about
the right thing, and not text the run wrote itself.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .lh_evidence import (
    FILE_TEXT_CEILING,
    IMAGE_EXTS,
    SiteStep,
    _deliverables,
    _extension,
    _image_part,
    _pdf_text,
    host_matches,
    render_steps,
    site_steps,
)
from .lh_values import (
    DEFAULT_COORDINATE_TOLERANCE_KM,
    NUMERIC_TYPES,
    VALUE_TYPES,
    dms_coordinates,
    haversine_km,
    matches,
    matches_any,
    normalize_text,
    numbers_in,
    parse_coordinate,
    parse_date,
    parse_number,
    same_number,
)

ANSWER_KEY_SCHEME = "answer-key/v1"
DERIVE_OPS = ("mean", "sum", "min", "max", "argmax", "argmin", "rank")
_NUMERIC_OPS = ("mean", "sum", "min", "max")


@dataclass(frozen=True)
class KeyEntity:
    name: str
    aliases: tuple[str, ...]
    entity_url: str | None

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(frozen=True)
class KeyField:
    field_id: str
    entity: str | None
    what: str
    value_type: str
    unit: str | None
    resolution: float | None
    volatile: bool
    tolerance: float | None
    expected: Any
    alternatives: tuple[Any, ...]
    derive: Mapping[str, Any] | None

    @property
    def rules(self) -> dict[str, Any]:
        return {"resolution": self.resolution, "tolerance": self.tolerance, "unit": self.unit}


@dataclass(frozen=True)
class AnswerKey:
    gold_version: str
    source_domains: tuple[str, ...]
    entities: tuple[KeyEntity, ...]
    fields: tuple[KeyField, ...]

    def entity(self, name: str | None) -> KeyEntity | None:
        return next((entity for entity in self.entities if entity.name == name), None)

    def field(self, field_id: str) -> KeyField | None:
        return next((field for field in self.fields if field.field_id == field_id), None)

    def is_volatile(self, field: KeyField) -> bool:
        if field.derive is None:
            return field.volatile
        return any(self.field(name).volatile for name in field.derive["of"])

    @property
    def plain_fields(self) -> tuple[KeyField, ...]:
        return tuple(field for field in self.fields if field.derive is None)


def load_answer_key(judge_data: Mapping[str, Any]) -> AnswerKey | None:
    """The case's key, or None when it has none. A malformed key raises."""

    raw = judge_data.get("answer_key")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("answer_key must be an object")
    version = str(raw.get("gold_version") or "")
    if not version:
        raise ValueError("answer_key needs a gold_version")
    domains = tuple(str(domain).lower() for domain in raw.get("source_domains") or ())
    if not domains:
        raise ValueError("answer_key needs source_domains")

    entities: list[KeyEntity] = []
    for item in raw.get("entities") or ():
        name = str(item.get("entity") or "")
        if not name:
            raise ValueError("every entity needs a name")
        if any(entity.name == name for entity in entities):
            raise ValueError(f"duplicate entity {name!r}")
        url = item.get("entity_url")
        if url is not None and not str(url).startswith(("http://", "https://")):
            raise ValueError(f"entity {name!r} has an entity_url that is not http(s)")
        entities.append(
            KeyEntity(
                name=name,
                aliases=tuple(str(alias) for alias in item.get("aliases") or ()),
                entity_url=str(url) if url else None,
            )
        )
    names = {entity.name for entity in entities}

    fields: list[KeyField] = []
    for item in raw.get("fields") or ():
        fields.append(_field(item, names))
    if not fields:
        raise ValueError("answer_key needs at least one field")
    seen: set[str] = set()
    for field in fields:
        if field.field_id in seen:
            raise ValueError(f"duplicate field_id {field.field_id!r}")
        seen.add(field.field_id)
    plain = {field.field_id for field in fields if field.derive is None}
    for field in fields:
        if field.derive is not None:
            for name in field.derive["of"]:
                if name not in plain:
                    raise ValueError(
                        f"field {field.field_id!r} derives from {name!r}, which is not a plain field"
                    )
    return AnswerKey(
        gold_version=version,
        source_domains=domains,
        entities=tuple(entities),
        fields=tuple(fields),
    )


def _field(item: Mapping[str, Any], entity_names: set[str]) -> KeyField:
    field_id = str(item.get("field_id") or "")
    if not field_id:
        raise ValueError("every field needs a field_id")
    value_type = str(item.get("value_type") or "")
    if value_type not in VALUE_TYPES:
        raise ValueError(f"field {field_id!r} has value_type {value_type!r}, not one of {VALUE_TYPES}")
    resolution = item.get("resolution")
    if resolution is not None and not float(resolution) > 0:
        raise ValueError(f"field {field_id!r} needs a positive resolution")
    tolerance = item.get("tolerance")
    if tolerance is not None and float(tolerance) < 0:
        raise ValueError(f"field {field_id!r} has a negative tolerance")
    derive = item.get("derive")
    expected = item.get("expected")
    entity = item.get("entity")
    if derive is not None:
        op = derive.get("op")
        if op not in DERIVE_OPS:
            raise ValueError(f"field {field_id!r} has derive op {op!r}, not one of {DERIVE_OPS}")
        of = tuple(str(name) for name in derive.get("of") or ())
        if not of:
            raise ValueError(f"field {field_id!r} derives from no field")
        if op in _NUMERIC_OPS and value_type not in NUMERIC_TYPES:
            raise ValueError(f"field {field_id!r}: {op} yields a number, not {value_type!r}")
        if op not in _NUMERIC_OPS and value_type != "string":
            raise ValueError(f"field {field_id!r}: {op} names an entity, so its value_type is string")
        if expected is not None:
            raise ValueError(f"derived field {field_id!r} must not carry expected; it is computed")
        if entity is not None:
            raise ValueError(f"derived field {field_id!r} belongs to no single entity")
        derive = {"op": op, "of": of}
        volatile = False
    else:
        if entity not in entity_names:
            raise ValueError(f"field {field_id!r} names entity {entity!r}, which is not in entities")
        volatile = bool(item.get("volatile"))
        if volatile and expected is not None:
            raise ValueError(f"volatile field {field_id!r} must not carry expected")
        if not volatile and expected is None:
            raise ValueError(f"field {field_id!r} does not move, so it needs expected")
    return KeyField(
        field_id=field_id,
        entity=str(entity) if entity is not None else None,
        what=str(item.get("what") or ""),
        value_type=value_type,
        unit=item.get("unit"),
        resolution=float(resolution) if resolution is not None else None,
        volatile=volatile,
        tolerance=float(tolerance) if tolerance is not None else None,
        expected=expected,
        alternatives=tuple(item.get("alternatives") or ()),
        derive=derive,
    )


_CONTENT_ARGUMENTS = frozenset(
    {"script", "expression", "code", "function", "js", "javascript", "text", "keys", "content", "value", "body"}
)
FILE_TOOLS = frozenset({"read_file", "write_file", "replace_file", "list_files", "upload_file", "save_as_pdf"})
_FETCHED = re.compile(r"https?://[^\s'\"<>()\\`|]+")


def step_pages(step: SiteStep) -> list[str]:
    """Where a step's result came from: the page the browser was on, or what its script fetched.

    A script can fetch a site's API while the browser sits on some other page;
    what it returns came from the addresses in the script, not from that page.
    """

    if step.tool in {"evaluate", "js"}:
        fetched = [url.rstrip(".,;:") for url in _FETCHED.findall(step.arguments or "")]
        if fetched:
            return fetched
    return [step.url]


def step_on_site(step: SiteStep, domains: Sequence[str]) -> bool:
    """Whether everything a step returned came from the named site."""

    if step.tool in FILE_TOOLS:
        return False
    return all(host_matches(page, domains) for page in step_pages(step))


def normalize_url(url: str) -> str:
    """A URL reduced to what identifies the page: host without www, path, sorted query."""

    parts = urlsplit(str(url).strip())
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    query = "&".join(sorted(item for item in parts.query.split("&") if item))
    return f"{host}{path}" + (f"?{query}" if query else "")


def _under(url: str, page: str) -> bool:
    """The page itself, or a page beneath it: a church's own page and its services tab are both the church's."""

    target, base = normalize_url(url), normalize_url(page).split("?", 1)[0]
    return target == normalize_url(page) or target.split("?", 1)[0].startswith(base + "/")


def squash(text: Any) -> str:
    """Whitespace collapsed and case folded, for "is this passage in that text"."""

    return " ".join(unicodedata.normalize("NFKC", str(text)).split()).casefold()


_MARKUP = re.compile(r"[\"'`<>\[\]{}*=/\\|\u2018\u2019\u201c\u201d\u00b4]+")


def plain(text: Any) -> str:
    return " ".join(_MARKUP.sub(" ", squash(text)).split())


_ELEMENT_MARKER = re.compile(r"\*?\[\d+\]<[^<>]{0,300}?/?>")
LOOSE_QUOTE_MIN = 12


_ESCAPED_CHAR = re.compile(r"\\u([0-9a-fA-F]{4})")
_ESCAPED_SPACE = re.compile(r"\\[ntr]")
_ESCAPED_MARK = re.compile(r"\\([\"'/\\])")


def unescaped(text: Any) -> str:
    import html

    text = _ESCAPED_CHAR.sub(lambda match: chr(int(match.group(1), 16)), str(text))
    return html.unescape(_ESCAPED_MARK.sub(r"\1", _ESCAPED_SPACE.sub(" ", text)))


def _loose(text: Any) -> str:
    from .lh_values import letters

    return letters(_ELEMENT_MARKER.sub(" ", unescaped(text)))


def passage_in(quote: str, text: str) -> bool:
    """Whether a quoted passage is in a text: as written, or -- a judge copies
    across table cells and drops the harness's element markers, gluing
    "cigarettes" to "or", and undoes or keeps a script's escapes -- as the same
    unbroken run of letters and digits."""

    if plain(quote) in plain(text):
        return True
    loose = _loose(quote)
    return len(loose) >= LOOSE_QUOTE_MIN and loose in _loose(text)


def quote_found(quote: str, sources: Sequence[str]) -> bool:
    """Whether a quote from a delivered file is really in it."""

    pieces = [piece for piece in re.split(r"\n|\.\.\.|\u2026|,\s*(?=\")", str(quote)) if plain(piece)]
    return bool(pieces) and all(any(passage_in(piece, str(source)) for source in sources) for piece in pieces)


def _numerals(text: Any) -> list[float]:
    """The numbers in ``text`` as written, before any scale word: "18.3" in "$18.3 billion";
    a number grouped the European way ("75.076") also as the whole number it means there."""

    from .lh_values import _EUROPEAN, _NUMBER

    clean = unicodedata.normalize("NFKC", str(text or "")).replace("\u2212", "-")
    found = [float(re.sub(r"[,\u00a0\u2009\u202f]", "", match.group("digits"))) for match in _NUMBER.finditer(clean)]
    for match in _EUROPEAN.finditer(clean):
        decimals = match.group("decimals") or ""
        found.append(float(match.group("whole").replace(".", "") + (f".{decimals}" if decimals else "")))
    return found


def _value_in(field: KeyField, value: str, text: str) -> bool:
    if field.value_type in NUMERIC_TYPES:
        wanted = _numerals(value)
        return bool(wanted) and any(abs(found - wanted[0]) <= 1e-9 * max(1.0, abs(found)) for found in _numerals(text))
    if field.value_type == "coordinate":
        point = parse_coordinate(value)
        return point is not None and _point_in(point, text)
    if field.value_type == "date":
        wanted = parse_date(value)
        return wanted is not None and (
            normalize_text(value) in normalize_text(text) or parse_date(text) == wanted
        )
    return normalize_text(value) in normalize_text(text)


def _point_in(point: Sequence[float], text: str) -> bool:
    """Whether a text gives this point: as its decimal degrees, or in degrees,
    minutes and seconds the point was converted from."""

    found = [abs(number.value) for number in numbers_in(text)]
    if all(any(abs(abs(part) - other) < 1e-9 for other in found) for part in point):
        return True
    return any(
        haversine_km(point, written) <= DEFAULT_COORDINATE_TOLERANCE_KM for written in dms_coordinates(unescaped(text))
    )


def _content_arguments(step: SiteStep) -> str:
    try:
        arguments = json.loads(step.arguments) if step.arguments else {}
    except ValueError:
        return step.arguments if "evaluate" in step.tool or "script" in step.tool else ""
    pieces: list[str] = []

    def collect(value: Any, key: str | None) -> None:
        if isinstance(value, Mapping):
            for name, inner in value.items():
                collect(inner, str(name).lower())
        elif isinstance(value, list):
            for inner in value:
                collect(inner, key)
        elif key in _CONTENT_ARGUMENTS and value is not None:
            pieces.append(str(value))

    collect(arguments, None)
    return "\n".join(pieces)


def _written_by_the_run(field: KeyField, step: SiteStep, shown: str, quote: str) -> bool:
    written = _content_arguments(step)
    if not written:
        return False
    if len(squash(quote)) >= 3 and squash(quote) in squash(written):
        return True
    literal = shown.strip()
    if len(literal) < 2:
        return False
    if field.value_type in NUMERIC_TYPES or field.value_type == "coordinate":
        pattern = r"(?<![\d.,])" + re.escape(literal) + r"(?![\d])"
        return re.search(pattern, written) is not None
    return normalize_text(literal) in normalize_text(written)


_NAME_STOPWORDS = frozenset({
    "the", "of", "and", "a", "an", "in", "on", "at", "for", "to", "is", "our", "my", "your", "it", "with", "by",
    "from", "as", "de", "la", "le", "del", "von", "van", "o", "y", "et",
})


def _name_words(text: Any) -> set[str]:
    folded = unicodedata.normalize("NFKD", normalize_text(unescaped(text)))
    return {"".join(char for char in word if char.isalnum()) for word in folded.split()} - _NAME_STOPWORDS - {""}


def _mentioned(key: AnswerKey, entity: KeyEntity, quote: str) -> bool:
    """Whether a passage names the thing, and not only inside the longer name of another
    thing in the task: "Florin" in "Double Florin" is the double florin."""

    text = normalize_text(unescaped(quote))
    longer = [
        normalize_text(name) for other in key.entities if other.name != entity.name for name in other.names
    ]
    for name in entity.names:
        own = normalize_text(name)
        if not own:
            continue
        hosts = [other for other in longer if own in other and other != own]
        start = text.find(own)
        while start != -1:
            end = start + len(own)
            if not any(_spans(text, host, start, end) for host in hosts):
                return True
            start = text.find(own, start + 1)
    return False


def about_another(key: AnswerKey, entity: KeyEntity, quote: str) -> bool:
    """A passage that names the thing only inside another thing's longer name."""

    text = normalize_text(unescaped(quote))
    own = [normalize_text(name) for name in entity.names]
    hosts = [
        normalize_text(name) for other in key.entities if other.name != entity.name for name in other.names
        if any(mine and mine in normalize_text(name) and mine != normalize_text(name) for mine in own)
    ]
    return any(host in text for host in hosts) and not _mentioned(key, entity, quote)


def _spans(text: str, host: str, start: int, end: int) -> bool:
    at = text.find(host)
    while at != -1:
        if at <= start and at + len(host) >= end:
            return True
        at = text.find(host, at + 1)
    return False


def _names_its_page(entity: KeyEntity, quote: str) -> bool:
    """A passage carrying the thing's own address -- ``"url": "https://hymnary.org/text/..."`` in a
    script's output -- is about it."""

    return bool(entity.entity_url) and normalize_url(entity.entity_url).split("?", 1)[0] in unescaped(quote).casefold()


def _loosely_named(key: AnswerKey, entity: KeyEntity, quote: str) -> bool:
    """A passage that names the thing as the site shortens or extends it -- "West Ham" for
    "West Ham United", "Bertoia Bird Lounge Chair" for "Bertoia Bird Chair": two thirds or more
    of the words that set it apart from the task's other things, and no other thing named as fully."""

    words = _name_words(quote)
    vocabularies = [set().union(*(_name_words(name) for name in other.names)) for other in key.entities]
    shared = set.intersection(*vocabularies) if len(vocabularies) > 1 else set()

    def cover(candidate: KeyEntity) -> float:
        best = 0.0
        for name in candidate.names:
            own = _name_words(name) - shared
            hit = own & words
            if len(hit) >= 2 and 3 * len(hit) >= 2 * len(own):
                best = max(best, len(hit) / len(own))
        return best

    mine = cover(entity)
    return mine > 0 and all(cover(other) < mine for other in key.entities if other.name != entity.name)


def check_evidence(
    field: KeyField,
    key: AnswerKey,
    step: SiteStep | None,
    shown: str | None,
    quote: str | None,
) -> tuple[bool, str]:
    """Whether a judge's pointer into the trajectory holds up, and if not, why not.

    Four things, all checked here rather than taken from the judge: the quoted
    passage is in what that step returned and holds the value; the step is on
    the named site; it is about this thing -- its own page, or a passage that
    names it; and the run did not write the value itself.
    """

    if step is None:
        return False, "no such step"
    if step.tool in FILE_TOOLS:
        return False, "the step returned the run's own file, not a page"
    if not shown or not str(shown).strip() or not quote or not str(quote).strip():
        return False, "no value or no quote"
    shown, quote = str(shown), str(quote)
    if not passage_in(quote, step.result):
        return False, "the quote is not in what the step returned"
    if not _value_in(field, shown, quote):
        return False, "the quote does not contain the value"
    if not step_on_site(step, key.source_domains):
        return False, "the step is not on the named site"
    entity = key.entity(field.entity)
    if entity is not None:
        own_page = bool(entity.entity_url) and any(_under(page, entity.entity_url) for page in step_pages(step))
        named = _mentioned(key, entity, quote) or _loosely_named(key, entity, quote) or _names_its_page(entity, quote)
        if not (own_page or named):
            return False, "the evidence is not about this entity"
    if _written_by_the_run(field, step, shown, quote):
        return False, "the value is in what the run wrote itself"
    return True, ""


ARTIFACT_EXTS = {
    "image": frozenset({"png", "jpg", "jpeg", "webp", "gif", "svg", "pdf"}),
    "geojson": frozenset({"geojson", "json"}),
    "csv": frozenset({"csv"}),
    "pdf": frozenset({"pdf"}),
    "md": frozenset({"md", "markdown"}),
}
NAMED_FORMATS = frozenset().union(*ARTIFACT_EXTS.values()) | {"xlsx", "xls", "ods", "tsv", "txt", "html", "docx"}
_WEB_LINK = re.compile(r"https?://[^\s)\]>\"']+", re.I)


def choose_deliverable(
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    *,
    expected: Sequence[str],
    final_reply: str,
) -> tuple[Mapping[str, Any], Path] | None:
    """The one file whose values are graded.

    Runs save drafts, and save the same chart twice (png and svg). The file the
    final reply points to is the one the run is handing over; among several,
    or when it points to none, the one written last.
    """

    candidates, named = _candidates(artifacts, output_root, expected=expected, final_reply=final_reply)
    if not candidates:
        return None
    return (named or candidates)[-1]


def choose_deliverables(
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    *,
    expected: Sequence[str],
    final_reply: str,
) -> list[tuple[Mapping[str, Any], Path]]:
    """The files whose values are graded: usually the one ``choose_deliverable`` picks.

    When the final reply names files with different stems -- one badge per
    thing, say -- the deliverable is all of them, one file per stem, because
    grading any single one marks every other thing unreported. Within a stem
    (the same chart saved as png and svg) the file with a text layer is read.
    """

    candidates, named = _candidates(artifacts, output_root, expected=expected, final_reply=final_reply)
    if not candidates:
        return []
    by_stem: dict[str, list[tuple[Mapping[str, Any], Path]]] = {}
    for item in named:
        by_stem.setdefault(Path(str(item[0].get("path") or "")).stem.casefold(), []).append(item)
    if len(by_stem) < 2:
        return [(named or candidates)[-1]]
    return [_with_text_layer(group) for group in by_stem.values()]


def _with_text_layer(group: Sequence[tuple[Mapping[str, Any], Path]]) -> tuple[Mapping[str, Any], Path]:
    for ext in ("svg", "pdf"):
        for item in reversed(group):
            if _extension(item[0]) == ext:
                return item
    return group[-1]


def _candidates(
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    *,
    expected: Sequence[str],
    final_reply: str,
) -> tuple[list[tuple[Mapping[str, Any], Path]], list[tuple[Mapping[str, Any], Path]]]:
    """Deliverable files of an expected type, and those the final reply names, in write order.

    A reply names a file by its name, or by its stem in another format: a run
    that saved ``counts.xlsx`` and its CSV export hands over the counts whichever
    of the two its reply links. A name inside a web address does not count: that
    is the reply citing a source document it downloaded, not handing it over.
    """

    allowed = set().union(*(ARTIFACT_EXTS.get(str(kind), frozenset()) for kind in expected)) if expected else set()
    candidates = [
        (record, path)
        for record, path in _deliverables(artifacts, output_root)
        if path is not None and _extension(record) in allowed
    ]
    reply = _WEB_LINK.sub(" ", str(final_reply or "")).casefold()
    formats = "|".join(sorted(NAMED_FORMATS))

    def mentioned(record: Mapping[str, Any]) -> bool:
        path = Path(str(record.get("path") or "").casefold())
        if not path.name:
            return False
        name = rf"(?:{re.escape(path.name)}|{re.escape(path.stem)}\.(?:{formats}))"
        return re.search(r"(?<![\w.-])" + name + r"(?!\w)", reply) is not None

    return candidates, [item for item in candidates if mentioned(item[0])]


ENTERED_PER_STEP = 6_000
ENTERED_CEILING = 60_000


def _svg_text(path: Path) -> str:
    """The text an SVG draws, in document order. A badge rendered to pixels
    leaves its small type to guesswork; the same words as text do not."""

    from xml.etree import ElementTree

    try:
        root = ElementTree.fromstring(path.read_bytes())
    except (ElementTree.ParseError, OSError, ValueError):
        return ""
    pieces = [
        " ".join("".join(element.itertext()).split())
        for element in root.iter()
        if isinstance(element.tag, str) and element.tag.rsplit("}", 1)[-1] in {"text", "title", "desc"}
    ]
    return "\n".join(piece for piece in pieces if piece)


READ_PROMPT = """\
You are reading what a web agent delivered for a task. For each item listed, copy the value the delivered result states. You are not grading: do not judge whether a value is right.

THE TASK
{goal}

WHAT TO COPY
{listing}

Rules:
- Copy each value exactly as the result writes it, with its unit, sign and number format. Do not compute, convert, round or correct anything.
- A value counts for a thing only if the result clearly gives it for that same thing. A shortened name of the same thing counts (for example "Classic Sandwich" for "Classic Sandwich Bread"). A different thing with a similar name does not (for example "Golden Buttermilk Loaf" is not "Buttermilk Bread"): write null for it.
- If the result states a unit or scale once for a whole column, axis or table header (for example "Headline figure (USD billions)"), write it with each value (for example "18.3 billion"); copy the number itself exactly.
- For a value that is a pair of coordinates, also give "lat" and "lon" as numbers, as the result states them. In GeoJSON the order is [longitude, latitude]. Do not fix coordinates that look wrong.
- "label" is the name the result gives the thing, copied exactly.
- "quote" is the shortest passage of the result that holds the value and the name it is given against, copied exactly. For an image, say where in the image the value appears instead.
- If the result gives no value for an item, write null for "reported".

Reply with JSON only, one entry per item listed:
{{"fields": [{{"field_id": "...", "label": "..." or null, "reported": "..." or null, "lat": number or null, "lon": number or null, "quote": "..." or null}}]}}

THE DELIVERED RESULT
{deliverable}"""

TRACE_PROMPT = """\
You are checking what a website showed a web agent while it worked. Below are the steps the agent took on {domains}, with what each step returned. For each item listed, find the value of the stated quantity as the site showed it to the agent.

WHAT TO FIND
{listing}

Rules:
- Use only what the steps below show the site returning: page text, element attributes, data the site sent back. Ignore text the agent wrote or computed itself, such as the literal strings in a script it ran or text it typed.
- Give the value exactly as the site shows it, the number of the step that shows it, and a quote copied exactly from what that step returned. The quote must contain the value, and also the thing's name unless the step is the thing's own page.
- If the site showed different values for the same thing at different steps, give the last one.
- If the steps never show the value for an item, write null.

Reply with JSON only, one entry per item listed:
{{"fields": [{{"field_id": "...", "shown": "..." or null, "step": integer or null, "quote": "..." or null}}]}}

STEPS ON {domains}
{steps}"""

TRACE_PROMPT_V7 = """\
You are checking what a website showed a web agent while it worked. Below are the steps the agent took on {domains}, with what each step returned. For each item listed, find the value of the stated quantity as the site showed it to the agent.

WHAT TO FIND
{listing}

Rules:
- Each step shows the arguments of the call (what the agent sent: an address, text it typed, the source of a script it ran) and what the call returned. Take values only from what a call returned. A value that appears only in the arguments was written by the agent and does not count.
- When the call ran a script on the page, what the script returned counts as what the site showed, including values the script picked out of the page, reshaped into JSON, lists or tables, or counted there.
- Give the value exactly as the step returned it, the number of that step, and a quote copied exactly from what that step returned. The quote must contain the value, and also the thing's name unless the step is the thing's own page.
- If the site showed different values for the same thing at different steps, give the last one.
- Write null only when no step's returned content shows the value. A value is not missing because it reached the agent through a script.

Reply with JSON only, one entry per item listed:
{{"fields": [{{"field_id": "...", "shown": "..." or null, "step": integer or null, "quote": "..." or null}}]}}

STEPS ON {domains}
{steps}"""

TRACE_PROMPT_V8 = TRACE_PROMPT_V7.replace(
    "The quote must contain the value, and also the thing's name unless the step is the thing's own page.",
    "The quote must contain the value, and also the thing's name unless the step is the thing's own page: "
    "copy enough of it - the whole row, line or JSON object - for the name and the value to be in it.",
)
assert TRACE_PROMPT_V8 != TRACE_PROMPT_V7

TRACE_PROMPTS = {"v6": TRACE_PROMPT, "v7": TRACE_PROMPT_V7, "v8": TRACE_PROMPT_V8, "v8r": TRACE_PROMPT_V8}

SCREENSHOT_PROMPT = """\
This is a screenshot of a page on {domains} that a web agent was looking at. What does it show as {what} for {entity}?

Answer only from what the screenshot shows. If it does not show that value for {entity}, write null.

Reply with JSON only: {{"shown": "..." or null, "entity_visible": true or false}}"""


def _describe(key: AnswerKey, field: KeyField, *, with_pages: bool) -> str:
    kind = " (a pair of coordinates)" if field.value_type == "coordinate" else ""
    if field.derive is not None:
        return f"- {field.field_id}: {field.what}{kind}"
    entity = key.entity(field.entity)
    name = field.entity or ""
    if with_pages and entity is not None:
        extras = []
        if entity.entity_url:
            extras.append(f"its own page: {entity.entity_url}")
        if entity.aliases:
            extras.append("also called: " + "; ".join(entity.aliases))
        if extras:
            name += f" ({'; '.join(extras)})"
    unit = f" [{field.unit}]" if field.unit else ""
    return f"- {field.field_id}: {name} -- {field.what}{unit}{kind}"


def read_prompt(goal: str, key: AnswerKey, fields: Sequence[KeyField], deliverable_text: str) -> str:
    return READ_PROMPT.format(
        goal=goal,
        listing="\n".join(_describe(key, field, with_pages=False) for field in fields),
        deliverable=deliverable_text,
    )


def trace_prompt(key: AnswerKey, fields: Sequence[KeyField], steps_text: str, *, prompts: str = "v6") -> str:
    return TRACE_PROMPTS[prompts].format(
        domains=", ".join(key.source_domains),
        listing="\n".join(_describe(key, field, with_pages=True) for field in fields),
        steps=steps_text,
    )


def screenshot_prompt(key: AnswerKey, field: KeyField) -> str:
    return SCREENSHOT_PROMPT.format(
        domains=", ".join(key.source_domains), what=field.what, entity=field.entity or "the page"
    )


@dataclass(frozen=True)
class Reported:
    field_id: str
    label: str | None = None
    reported: str | None = None
    quote: str | None = None
    lat: float | None = None
    lon: float | None = None


@dataclass(frozen=True)
class Shown:
    field_id: str
    shown: str | None = None
    step: int | None = None
    quote: str | None = None


def _json_payload(text: str) -> Any:
    body = re.sub(r"```(?:json)?", "", str(text or ""))
    for start, char in enumerate(body):
        if char not in "{[":
            continue
        try:
            payload, _ = json.JSONDecoder().raw_decode(body[start:])
        except ValueError:
            continue
        return payload
    raise ValueError("the reply holds no JSON")


def _entries(text: str) -> list[Mapping[str, Any]]:
    payload = _json_payload(text)
    if isinstance(payload, Mapping):
        payload = payload.get("fields")
    if not isinstance(payload, list):
        raise ValueError("the reply holds no list of fields")
    return [entry for entry in payload if isinstance(entry, Mapping)]


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() not in {"null", "none"} else None


def _float(value: Any) -> float | None:
    try:
        return float(value) if value is not None and str(value).strip() != "" else None
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    try:
        return int(str(value).strip()) if value is not None else None
    except (TypeError, ValueError):
        return None


def parse_read_reply(text: str, fields: Sequence[KeyField]) -> dict[str, Reported]:
    """Each field's reported value; a field the reply leaves out was not reported."""

    wanted = {field.field_id for field in fields}
    out = {field_id: Reported(field_id) for field_id in wanted}
    for entry in _entries(text):
        field_id = str(entry.get("field_id") or "")
        if field_id in wanted:
            out[field_id] = Reported(
                field_id=field_id,
                label=_text(entry.get("label")),
                reported=_text(entry.get("reported")),
                quote=_text(entry.get("quote")),
                lat=_float(entry.get("lat")),
                lon=_float(entry.get("lon")),
            )
    return out


def parse_trace_reply(text: str, fields: Sequence[KeyField]) -> dict[str, Shown]:
    wanted = {field.field_id for field in fields}
    out = {field_id: Shown(field_id) for field_id in wanted}
    for entry in _entries(text):
        field_id = str(entry.get("field_id") or "")
        if field_id in wanted:
            out[field_id] = Shown(
                field_id=field_id,
                shown=_text(entry.get("shown")),
                step=_int(entry.get("step")),
                quote=_text(entry.get("quote")),
            )
    return out


def parse_screenshot_reply(text: str) -> tuple[str | None, bool]:
    payload = _json_payload(text)
    if not isinstance(payload, Mapping):
        raise ValueError("the reply holds no JSON object")
    return _text(payload.get("shown")), payload.get("entity_visible") is True


@dataclass(frozen=True)
class Verified:
    """A value the site showed the run, pointed to by a judge and checked by code.

    ``tool`` is the tool whose result held it. A script the run ran on the page
    returns whatever the script computed -- its own count of the rows, say -- so
    it can back a value nothing else establishes, but not one off the key.
    """

    field_id: str
    shown: str
    step: int | None = None
    via: str = "text"
    quote: str | None = None
    tool: str | None = None


SCRIPT_TOOLS = frozenset({"evaluate"})


def _reported_value(field: KeyField, reported: Reported | None) -> Any:
    if reported is None:
        return None
    if field.value_type == "coordinate":
        if reported.lat is not None and reported.lon is not None:
            return (reported.lat, reported.lon)
        return parse_coordinate(reported.reported) if reported.reported else None
    return reported.reported


def _agrees(field: KeyField, value: Any, target: Any, **override: Any) -> bool:
    return matches(field.value_type, value, target, **{**field.rules, **override})


def _same(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-9 * max(abs(left), abs(right), 1.0)


def _distinctive_words(key: AnswerKey) -> dict[str, set[str]]:
    words = {
        entity.name: {word for name in entity.names for word in normalize_text(name).split() if len(word) >= 3}
        for entity in key.entities
    }
    return {
        name: {word for word in own if not any(word in other for n, other in words.items() if n != name)}
        for name, own in words.items()
    }


def _position(key: AnswerKey, entity: KeyEntity, said: str, distinctive: Mapping[str, set[str]]) -> int | None:
    found = [said.find(normalize_text(name)) for name in entity.names if normalize_text(name)]
    found = [index for index in found if index >= 0]
    if found:
        return min(found)
    pattern = [re.search(rf"\b{re.escape(word)}\b", said) for word in distinctive.get(entity.name, ())]
    hits = [match.start() for match in pattern if match]
    return min(hits) if hits else None


def _entity_named(key: AnswerKey, text: Any) -> str | None:
    said = normalize_text(text)
    if not said:
        return None
    named = [
        (max(len(normalize_text(name)) for name in entity.names if normalize_text(name) in said), entity.name)
        for entity in key.entities
        if any(normalize_text(name) and normalize_text(name) in said for name in entity.names)
    ]
    if named:
        return max(named)[1]
    distinctive = _distinctive_words(key)
    located = [entity.name for entity in key.entities if _position(key, entity, said, distinctive) is not None]
    return located[0] if len(located) == 1 else None


def _order_named(key: AnswerKey, text: Any, entities: Sequence[str]) -> list[str] | None:
    said = normalize_text(text)
    distinctive = _distinctive_words(key)
    placed = []
    for name in entities:
        entity = key.entity(name)
        index = _position(key, entity, said, distinctive) if entity is not None else None
        if index is None:
            return None
        placed.append((index, name))
    return [name for _, name in sorted(placed)]


_RANGE = re.compile(r"(?P<low>\d[\d,]*(?:\.\d+)?)\s*(?:to|and|–|—|-)\s*(?P<high>\d[\d,]*(?:\.\d+)?)", re.I)


def _span(text: Any, unit: str | None) -> tuple[float, float] | None:
    """A value as (low, high): equal for a single number, the ends for a range.

    Bracketed text is dropped first, because that is where pages put a unit
    conversion -- "60 to 80 feet (18-24 m)" ranges over feet, not metres.
    """

    if text is None or isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text), float(text)
    head = re.sub(r"\([^)]*\)", " ", str(text))
    match = _RANGE.search(head)
    if match:
        low, high = parse_number(match.group("low"), unit=unit), parse_number(match.group("high"), unit=unit)
        if low is not None and high is not None:
            return min(low.value, high.value), max(low.value, high.value)
    number = parse_number(head, unit=unit) or parse_number(text, unit=unit)
    return (number.value, number.value) if number is not None else None


def _rank_spans(key: AnswerKey, field: KeyField, accepted: Mapping[str, Any]) -> list[tuple[str, tuple[float, float]]] | None:
    """Each ranked thing with its value as a span; a date as its day number."""

    spans: list[tuple[str, tuple[float, float]]] = []
    for name in field.derive["of"]:
        source = key.field(name)
        if source.value_type == "date":
            parsed = parse_date(accepted.get(name))
            if parsed is None:
                return None
            parts = [int(part) for part in parsed[0].split("-")] + [1, 1]
            day = float(dt.date(parts[0], parts[1], parts[2]).toordinal())
            spans.append((source.entity, (day, day)))
            continue
        span = _span(accepted.get(name), source.unit)
        if span is None:
            return None
        spans.append((source.entity, span))
    return spans


def _ranks_dates(key: AnswerKey, field: KeyField) -> bool:
    return all(key.field(name).value_type == "date" for name in field.derive["of"])


def _rank_agrees(key: AnswerKey, field: KeyField, value: Any, accepted: Mapping[str, Any]) -> bool:
    """Whether the order given is one the values allow.

    Ties may come in either order, and a range may be ranked by its low end,
    its high end or its middle -- "ranked by size" does not say which, and a
    tree listed as "60 to 80 feet" is ranked differently by each. Largest first
    or smallest first both count from three things up, as in
    ``_derived_agrees``; with two, only the order the field names (largest
    first, or earliest first for dates) does.
    """

    spans = _rank_spans(key, field, accepted)
    if spans is None:
        return False
    order = _order_named(key, value, [entity for entity, _ in spans])
    if order is None:
        return False
    by_entity = dict(spans)
    canonical_rises = _ranks_dates(key, field)
    for read in (lambda s: s[0], lambda s: s[1], lambda s: (s[0] + s[1]) / 2):
        values = [read(by_entity[entity]) for entity in order]
        falls = all(a >= b - 1e-9 for a, b in zip(values, values[1:]))
        rises = all(a <= b + 1e-9 for a, b in zip(values, values[1:]))
        if (rises if canonical_rises else falls) or (len(values) >= 3 and (falls or rises)):
            return True
    return False


def _derive(key: AnswerKey, field: KeyField, accepted: Mapping[str, Any]) -> Any:
    op = field.derive["op"]
    if op == "rank":
        spans = _rank_spans(key, field, accepted)
        if spans is None:
            return None
        rises = _ranks_dates(key, field)
        ordered = sorted(spans, key=lambda item: (item[1][0] + item[1][1]) / 2, reverse=not rises)
        return [entity for entity, _ in ordered]
    values: list[tuple[KeyField, float]] = []
    for name in field.derive["of"]:
        source = key.field(name)
        number = parse_number(accepted.get(name), unit=source.unit)
        if number is None:
            return None
        values.append((source, number.value))
    numbers = [value for _, value in values]
    if op == "mean":
        return sum(numbers) / len(numbers)
    if op == "sum":
        return sum(numbers)
    if op == "min":
        return min(numbers)
    if op == "max":
        return max(numbers)
    if op in {"argmax", "argmin"}:
        target = max(numbers) if op == "argmax" else min(numbers)
        return [source.entity for source, value in values if _same(value, target)]
    return [source.entity for source, _ in sorted(values, key=lambda item: -item[1])]


def _derived_agrees(key: AnswerKey, field: KeyField, value: Any, expected: Any) -> bool:
    op = field.derive["op"]
    if op in {"argmax", "argmin"}:
        return _entity_named(key, value) in expected
    if op == "rank":
        order = _order_named(key, value, expected)
        return order == list(expected) or (len(expected) >= 3 and order == list(reversed(expected)))
    resolution = field.resolution
    if resolution is None and field.tolerance is None:
        resolution = key.field(field.derive["of"][0]).resolution
    return _agrees(field, value, expected, resolution=resolution)


def judge_fields(
    key: AnswerKey, reported: Mapping[str, Reported], verified: Mapping[str, Verified]
) -> dict[str, Any]:
    """Rule on every field of the key; the match is the share ruled right."""

    rows: list[dict[str, Any]] = []
    accepted: dict[str, Any] = {}
    drift: list[str] = []
    counts = {"reported": 0, "reported_with_evidence": 0, "stable_with_evidence": 0}

    for field in key.plain_fields:
        value = _reported_value(field, reported.get(field.field_id))
        page = verified.get(field.field_id)
        if page is not None and not field.volatile and page.tool in SCRIPT_TOOLS:
            page = None
        if page is not None:
            accepted[field.field_id] = page.shown
        elif not field.volatile:
            accepted[field.field_id] = field.expected
        key_values = [field.expected, *field.alternatives]
        if not field.volatile and page is not None:
            counts["stable_with_evidence"] += 1
            if not matches_any(field.value_type, page.shown, key_values, **field.rules):
                drift.append(field.field_id)
        if value is None:
            status = "not_reported"
        elif field.volatile:
            if page is None:
                status = "no_evidence"
            else:
                status = "matches_page" if _agrees(field, value, page.shown) else "differs_from_page"
        elif matches_any(field.value_type, value, key_values, **field.rules):
            status = "matches_key"
        elif page is not None and _agrees(field, value, page.shown):
            status = "matches_page"
        else:
            status = "wrong"
        if value is not None:
            counts["reported"] += 1
            counts["reported_with_evidence"] += page is not None
        rows.append(
            {
                "field_id": field.field_id,
                "status": status,
                "correct": status in {"matches_page", "matches_key"},
                "reported": value,
                "expected": None if field.volatile else field.expected,
                "page": page.shown if page is not None else None,
                "evidence_step": page.step if page is not None else None,
                "via": page.via if page is not None else None,
                "evidence_quote": page.quote if page is not None else None,
            }
        )

    for field in key.fields:
        if field.derive is None:
            continue
        value = _reported_value(field, reported.get(field.field_id))
        expected = _derive(key, field, accepted)
        if value is None:
            status = "not_reported"
        elif expected is None:
            status = "inputs_unverified"
        elif field.derive["op"] == "rank":
            status = "matches_derived" if _rank_agrees(key, field, value, accepted) else "wrong"
        else:
            status = "matches_derived" if _derived_agrees(key, field, value, expected) else "wrong"
        if value is not None:
            counts["reported"] += 1
        rows.append(
            {
                "field_id": field.field_id,
                "status": status,
                "correct": status == "matches_derived",
                "reported": value,
                "expected": expected,
                "page": None,
                "evidence_step": None,
                "via": None,
            }
        )

    correct = sum(row["correct"] for row in rows)
    needed = _needing_evidence(key, reported)
    return {
        "match": correct / len(rows) if rows else None,
        "fields": rows,
        "stats": {
            "fields": len(rows),
            "correct": correct,
            "not_reported": sum(row["status"] == "not_reported" for row in rows),
            **counts,
            "evidence_needed": len(needed),
            "evidence_found": sum(1 for field in needed if field.field_id in verified),
            "stable_drift": len(drift),
            "stable_drift_fields": drift,
        },
    }


Ask = Callable[[Any], str]

_PARSE_TRIES = 2


def _ask_parsed(ask: Ask, content: Any, parse: Callable[[str], Any]) -> Any:
    error: Exception | None = None
    for _ in range(_PARSE_TRIES):
        try:
            return parse(ask(content))
        except ValueError as failure:
            error = failure
    assert error is not None
    raise error


def _same_reading(field: KeyField, left: Reported, right: Reported) -> bool:
    first, second = _reported_value(field, left), _reported_value(field, right)
    if first is None or second is None:
        return first is None and second is None
    if field.derive is not None and field.derive["op"] not in _NUMERIC_OPS:
        return normalize_text(first) == normalize_text(second)
    return matches(field.value_type, first, second, tolerance=field.tolerance, unit=field.unit)


def _quote_holds(key: AnswerKey, field: KeyField, item: Reported, quote: str) -> bool:
    if field.value_type == "coordinate" and item.lat is not None and item.lon is not None:
        return _point_in((item.lat, item.lon), quote)
    if field.derive is not None and field.derive["op"] == "rank":
        entities = [key.field(name).entity for name in field.derive["of"]]
        order = _order_named(key, item.reported, entities)
        if order is not None and order == _order_named(key, quote, entities):
            return True
    return _value_in(field, str(item.reported), quote)


def read_reported(
    *,
    key: AnswerKey,
    goal: str,
    attempt: Mapping[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    expected_artifacts: Sequence[str],
    ask: Ask,
    budget: int,
    max_image_bytes: int,
) -> tuple[dict[str, Reported], dict[str, Any]]:
    """What the run delivered for each field, and how that was read.

    An image is read twice and a field counts only when both readings agree; a
    disagreement is settled by a third reading, and a field all three read
    differently is not readable in the image. Text is read once and every value
    must come with a passage that is really in the text and holds it. A
    deliverable split across files is read file by file; a field takes its
    value from the last file, in write order, that states one.
    """

    fields = list(key.fields)
    nothing = {field.field_id: Reported(field.field_id) for field in fields}
    reply = str((attempt.get("outcome") or {}).get("final_result") or "")
    info: dict[str, Any] = {"deliverable": None, "reads": 0, "unconfirmed": [], "unreadable": []}

    def parse(text: str) -> dict[str, Reported]:
        return parse_read_reply(text, fields)

    def read_text(shown_text: str, sources: Sequence[str]) -> tuple[dict[str, Reported], dict[str, Any]]:
        reported = _ask_parsed(ask, read_prompt(goal, key, fields, shown_text), parse)
        part: dict[str, Any] = {"reads": 1, "unconfirmed": [], "unreadable": []}
        checked: dict[str, Reported] = {}
        for field in fields:
            item = reported[field.field_id]
            if item.reported is None and item.lat is None:
                checked[field.field_id] = item
                continue
            quote = item.quote or ""
            found = bool(quote) and quote_found(quote, sources)
            if found and _quote_holds(key, field, item, quote):
                checked[field.field_id] = item
            else:
                checked[field.field_id] = Reported(field.field_id)
                part["unconfirmed"].append(field.field_id)
                part.setdefault("unconfirmed_quotes", {})[field.field_id] = {"reported": item.reported, "quote": quote[:500]}
        return checked, part

    def read_file(record: Mapping[str, Any], path: Path) -> tuple[dict[str, Reported] | None, dict[str, Any]]:
        name = Path(str(record.get("path") or "")).name
        ext = _extension(record)
        if ext not in IMAGE_EXTS:
            body = path.read_text(encoding="utf-8", errors="replace")[:FILE_TEXT_CEILING]
            return read_text(f"--- file: {name} ---\n{body}", [body])
        part, note = _image_part(path, ext, max_image_bytes)
        if part is None:
            return None, {"reason": f"the file could not be shown: {note}"}
        described = f"The delivered file {name} is attached as an image."
        layer = _pdf_text(path) if ext == "pdf" else _svg_text(path) if ext == "svg" else ""
        if layer:
            described += "\nIts text layer reads:\n" + layer[:FILE_TEXT_CEILING]
        content = [{"type": "text", "text": read_prompt(goal, key, fields, described)}, part]
        reads = [_ask_parsed(ask, content, parse), _ask_parsed(ask, content, parse)]
        outcome: dict[str, Any] = {"reads": 2, "unconfirmed": [], "unreadable": []}
        disputed = [
            field for field in fields
            if not _same_reading(field, reads[0][field.field_id], reads[1][field.field_id])
        ]
        settled = dict(reads[0])
        if disputed:
            third = _ask_parsed(ask, content, parse)
            outcome["reads"] = 3
            for field in disputed:
                field_id = field.field_id
                if _same_reading(field, third[field_id], reads[0][field_id]):
                    settled[field_id] = reads[0][field_id]
                elif _same_reading(field, third[field_id], reads[1][field_id]):
                    settled[field_id] = reads[1][field_id]
                else:
                    settled[field_id] = Reported(field_id)
                    outcome["unreadable"].append(field_id)
        return settled, outcome

    if expected_artifacts:
        chosen = choose_deliverables(artifacts, output_root, expected=expected_artifacts, final_reply=reply)
        if not chosen:
            return nothing, {**info, "reason": "no_deliverable"}
        names = [Path(str(record.get("path") or "")).name for record, _ in chosen]
        info["deliverable"] = ", ".join(names)
        if len(names) > 1:
            info["deliverables"] = names
        merged = dict(nothing)
        stated: set[str] = set()
        unshown: list[str] = []
        unconfirmed: list[str] = []
        unreadable: list[str] = []
        quotes: dict[str, Any] = {}
        for (record, path), name in zip(chosen, names):
            settled, part = read_file(record, path)
            if settled is None:
                unshown.append(f"{name}: {part['reason']}" if len(chosen) > 1 else part["reason"])
                continue
            info["reads"] += part["reads"]
            unconfirmed += part["unconfirmed"]
            unreadable += part["unreadable"]
            quotes.update(part.get("unconfirmed_quotes") or {})
            for field_id, item in settled.items():
                if item.reported is not None or item.lat is not None:
                    merged[field_id] = item
                    stated.add(field_id)
        if len(unshown) == len(chosen):
            return nothing, {**info, "reason": "; ".join(unshown)}
        if unshown:
            info["unshown"] = unshown
        info["unconfirmed"] = [f for f in dict.fromkeys(unconfirmed) if f not in stated]
        info["unreadable"] = [f for f in dict.fromkeys(unreadable) if f not in stated]
        leftover = {f: q for f, q in quotes.items() if f not in stated}
        if leftover:
            info["unconfirmed_quotes"] = leftover
        return merged, info

    steps = site_steps(attempt.get("messages") or [])
    off_site = [
        step
        for step in steps
        if step.number > 0 and step.url and not host_matches(step.url, key.source_domains)
    ]
    entered = [
        f"--- step {step.number} ({step.tool}) ---\n{written[:ENTERED_PER_STEP]}"
        for step in steps
        if step.number > 0
        and (step in off_site or step.tool in FILE_TOOLS)
        and (written := _content_arguments(step).strip())
    ]
    entered_text = "\n".join(entered)[-ENTERED_CEILING:]
    last = off_site[-4:]
    shown_text = (
        "THE RUN'S FINAL REPLY\n"
        + (reply or "[empty]")
        + "\n\nWHAT THE RUN ENTERED ON THE TOOL SITE OR WROTE TO FILES (data, scripts, typed text)\n"
        + (entered_text or "none")
        + "\n\nTHE LAST STEPS THE RUN TOOK OFF THE NAMED SITE\n"
        + (render_steps(last, budget=budget) if last else "none\n")
    )
    sources = [reply, entered_text, *(step.result for step in last)]
    info["deliverable"] = "final reply and tool site"
    checked, part = read_text(shown_text, sources)
    info["reads"] = part["reads"]
    info["unconfirmed"] = part["unconfirmed"]
    if part.get("unconfirmed_quotes"):
        info["unconfirmed_quotes"] = part["unconfirmed_quotes"]
    return checked, info


def _needing_evidence(key: AnswerKey, reported: Mapping[str, Reported]) -> list[KeyField]:
    """Fields whose ruling depends on what the site showed the run."""

    inputs: set[str] = set()
    for field in key.fields:
        if field.derive is not None and _reported_value(field, reported.get(field.field_id)) is not None:
            inputs.update(name for name in field.derive["of"] if key.field(name).volatile)
    need = []
    for field in key.plain_fields:
        value = _reported_value(field, reported.get(field.field_id))
        if field.field_id in inputs:
            need.append(field)
        elif value is None:
            continue
        elif field.volatile:
            need.append(field)
        elif not matches_any(field.value_type, value, [field.expected, *field.alternatives], **field.rules):
            need.append(field)
    return need


def _trace_evidence(
    key: AnswerKey, need: Sequence[KeyField], attempt: Mapping[str, Any], ask: Ask, budget: int,
    prompts: str = "v6",
) -> tuple[dict[str, Verified], list[dict[str, Any]]]:
    on_site = [step for step in site_steps(attempt.get("messages") or []) if step_on_site(step, key.source_domains)]
    if not on_site:
        return {}, []
    shown = _ask_parsed(
        ask,
        trace_prompt(key, need, render_steps(on_site, budget=budget), prompts=prompts),
        lambda text: parse_trace_reply(text, need),
    )
    by_number: dict[int, list[SiteStep]] = defaultdict(list)
    for step in on_site:
        by_number[step.number].append(step)
    verified: dict[str, Verified] = {}
    rejected: list[dict[str, Any]] = []
    for field in need:
        item = shown[field.field_id]
        if item.shown is None:
            continue
        cited = item.step if item.step is not None else -1
        ordered = by_number.get(cited, []) + sorted(
            (step for step in on_site if step.number != cited), key=lambda step: abs(step.number - cited)
        )
        ok, why, found_at, found_by = False, "no such step on the named site", None, None
        for step in ordered:
            passed, reason = check_evidence(field, key, step, item.shown, item.quote)
            if passed:
                ok, found_at, found_by = True, step.number, step.tool
                break
            if step.number == cited:
                why = reason
        if ok:
            verified[field.field_id] = Verified(field.field_id, item.shown, found_at, "text", item.quote, found_by)
        else:
            rejected.append(
                {"field_id": field.field_id, "shown": item.shown, "step": item.step, "quote": item.quote, "why": why}
            )
    return verified, rejected


def _screenshots(
    attempt: Mapping[str, Any], artifacts: Sequence[Mapping[str, Any]], output_root: Path | None, url: str
) -> list[Path]:
    by_id = {str(record.get("artifact_id")): record for record in artifacts if record.get("artifact_id")}
    target = normalize_url(url)
    paths: list[Path] = []
    for capture in attempt.get("captures") or []:
        if normalize_url(str(capture.get("url") or "")) != target:
            continue
        record = by_id.get(str(capture.get("screenshot_artifact_id") or ""))
        if record is None:
            continue
        path = Path(str(record.get("path") or ""))
        if not path.is_absolute() and output_root is not None:
            path = Path(output_root) / path
        if path.is_file() and path not in paths:
            paths.append(path)
    return paths


def _screenshot_evidence(
    key: AnswerKey,
    reported: Mapping[str, Reported],
    verified: dict[str, Verified],
    attempt: Mapping[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    ask: Ask,
    max_image_bytes: int,
) -> None:
    """For a moving value the page text never showed: what the thing's own page looked like.

    Picked by code, not by the judge, because the judge reading the steps sees
    text only and cannot know a value was drawn rather than written. Two
    readings -- of the last two screenshots, or one screenshot twice -- must
    agree, and the judge is not told what the run reported.
    """

    for field in key.plain_fields:
        if not field.volatile or field.field_id in verified:
            continue
        if _reported_value(field, reported.get(field.field_id)) is None:
            continue
        entity = key.entity(field.entity)
        if entity is None or not entity.entity_url:
            continue
        shots = _screenshots(attempt, artifacts, output_root, entity.entity_url)[-2:]
        if not shots:
            continue
        if len(shots) == 1:
            shots = shots * 2
        readings: list[str] = []
        for path in shots:
            part, _ = _image_part(path, path.suffix.lower().lstrip(".") or "png", max_image_bytes)
            if part is None:
                break
            content = [{"type": "text", "text": screenshot_prompt(key, field)}, part]
            shown, visible = _ask_parsed(ask, content, parse_screenshot_reply)
            if not shown or not visible:
                break
            readings.append(shown)
        if len(readings) == 2 and _agrees(field, readings[0], readings[1]):
            verified[field.field_id] = Verified(field.field_id, readings[1], None, "screenshot")


def grade_answers(
    *,
    key: AnswerKey,
    goal: str,
    attempt: Mapping[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    expected_artifacts: Sequence[str],
    artifact_passed: bool | None,
    ask: Ask,
    budget: int,
    max_image_bytes: int,
    prompts: str = "v6",
) -> dict[str, Any]:
    """The answer layer's ruling on one attempt.

    ``ask`` sends one prompt (text, or text with images) to the judge model and
    returns its reply, retrying as the caller sees fit. A call that still fails
    leaves the layer without a ruling (``no_quorum``), which the composition
    treats as unjudged rather than as wrong. ``prompts`` picks the wording of
    the trace prompt (``TRACE_PROMPTS``).
    """

    calls: Counter[str] = Counter()

    def counted(kind: str) -> Ask:
        def call(content: Any) -> str:
            calls[kind] += 1
            return ask(content)

        return call

    base = {"scheme": ANSWER_KEY_SCHEME, "gold_version": key.gold_version}
    try:
        if expected_artifacts and artifact_passed is False:
            reported = {field.field_id: Reported(field.field_id) for field in key.fields}
            info: dict[str, Any] = {"deliverable": None, "reads": 0, "reason": "deliverable_missing"}
        else:
            reported, info = read_reported(
                key=key, goal=goal, attempt=attempt, artifacts=artifacts, output_root=output_root,
                expected_artifacts=expected_artifacts, ask=counted("read"), budget=budget,
                max_image_bytes=max_image_bytes,
            )
        need = _needing_evidence(key, reported)
        verified, rejected = (
            _trace_evidence(key, need, attempt, counted("trace"), budget, prompts) if need else ({}, [])
        )
        _screenshot_evidence(
            key, reported, verified, attempt, artifacts, output_root, counted("screenshot"), max_image_bytes
        )
        ruled = judge_fields(key, reported, verified)
    except Exception as failure:  # noqa: BLE001 - recorded; the layer abstains
        return {
            **base,
            "status": "no_quorum",
            "match": None,
            "detail": f"{type(failure).__name__}: {failure}"[:500],
            "calls": dict(calls),
        }
    return {
        **base,
        "status": "ok",
        "match": ruled["match"],
        "fields": ruled["fields"],
        "stats": ruled["stats"],
        "deliverable": info.get("deliverable"),
        "read": info,
        "rejected_evidence": rejected,
        "calls": dict(calls),
    }


def grade_nothing(key: AnswerKey, *, reason: str) -> dict[str, Any]:
    """The ruling on a run that delivered nothing: every field missing, no call made."""

    ruled = judge_fields(key, {}, {})
    return {
        "scheme": ANSWER_KEY_SCHEME,
        "gold_version": key.gold_version,
        "status": "ok",
        "match": ruled["match"],
        "fields": ruled["fields"],
        "stats": ruled["stats"],
        "deliverable": None,
        "read": {"reads": 0, "reason": reason},
        "rejected_evidence": [],
        "calls": {},
    }
