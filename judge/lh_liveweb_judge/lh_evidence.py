"""The long-horizon judge's view of a run: every step, then what it delivered.

What makes a long run long is page text, and most of it repeats: a snapshot
identical to an earlier one is shown once and pointed to, and a page revisited
with changes shows only the lines that are new.

Files the run delivered are shown after the steps. Text files go in as text;
images go in as images, with svg and pdf rendered to PNG first, because a judge
asked about "the rendered file saved" has to be able to look at it.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

EVIDENCE_VERSION = "lh-evidence/v3"

_OBSERVATION = re.compile(r"<browser_observation>.*?</browser_observation>", re.S)
_ELEMENT_ID = re.compile(r"\[\d+\]")
_URL_LINE = re.compile(r"^URL: *(.*)$", re.M)
_TITLE_LINE = re.compile(r"^Title: *(.*)$", re.M)

DIFF_SHARE = 0.5

MARKER_RESERVE = 72

FILE_TEXT_CEILING = 200_000

NOT_AN_IMAGE = "the file is not a valid image"

ENDPOINT_IMAGE_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "GIF": "image/gif", "WEBP": "image/webp"}

TEXT_EXTS = {
    "csv", "tsv", "json", "geojson", "ndjson", "jsonl", "md", "markdown", "txt",
    "html", "htm", "xml", "kml", "gpx", "sql", "yaml", "yml", "ics", "vcf",
}
IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "gif", "svg", "pdf"}
_MEDIA_EXTS = {
    "text/csv": "csv",
    "text/html": "html",
    "text/markdown": "md",
    "text/plain": "txt",
    "application/json": "json",
    "application/geo+json": "geojson",
    "application/sql": "sql",
    "application/xml": "xml",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/svg+xml": "svg",
    "application/pdf": "pdf",
    "application/zip": "zip",
}


@dataclass
class _Part:
    """One stretch of evidence text. ``kind`` decides whether it can be cut."""

    text: str
    kind: str
    shown: int | None = None

    def render(self) -> str:
        if self.kind == "fixed" or self.shown is None or self.shown >= len(self.text):
            return self.text
        hidden = len(self.text) - self.shown
        return (
            self.text[: self.shown]
            + f"\n[... {hidden:,} of {len(self.text):,} characters not shown ...]"
        )


@dataclass
class Evidence:
    text: str
    images: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256(self.text.encode("utf-8"))
        for image in self.images:
            digest.update(str((image.get("image_url") or {}).get("url") or "").encode("ascii"))
        return digest.hexdigest()


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "text":
                pieces.append(str(part.get("text") or ""))
            elif isinstance(part, Mapping) and part.get("type") in {"image_url", "input_image"}:
                pieces.append("[image]")
            else:
                pieces.append(json.dumps(part, ensure_ascii=False))
        return "\n".join(pieces)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


class _Pages:
    """Remembers every snapshot shown, so a repeat can point back to it."""

    def __init__(self) -> None:
        self.first_seen: dict[str, int] = {}
        self.last_by_url: dict[str, tuple[int, set[str]]] = {}
        self.counts: Counter[str] = Counter()

    def parts(self, step: int, block: str) -> list[_Part]:
        lines = block.splitlines()
        normal = [_ELEMENT_ID.sub("", line).strip() for line in lines]
        key = hashlib.sha1("\n".join(normal).encode("utf-8")).hexdigest()
        url_match = _URL_LINE.search(block)
        url = url_match.group(1).strip() if url_match else ""
        if key in self.first_seen:
            self.counts["same_as_earlier"] += 1
            return [_Part(f"page: [same page text as step {self.first_seen[key]}]\n", "fixed")]
        self.first_seen[key] = step
        earlier = self.last_by_url.get(url) if url else None
        self.last_by_url[url] = (step, set(normal))
        if earlier is not None:
            earlier_step, earlier_lines = earlier
            new = [line for line, plain in zip(lines, normal) if plain and plain not in earlier_lines]
            new_text = "\n".join(new)
            if len(new_text) < DIFF_SHARE * len(block):
                self.counts["shown_as_new_lines"] += 1
                if not new:
                    return [_Part(f"page: [same page text as step {earlier_step}, element numbers aside]\n", "fixed")]
                return [
                    _Part(f"page: [same page as step {earlier_step}, plus these lines:]\n", "fixed"),
                    _Part(new_text + "\n", "page"),
                ]
        self.counts["shown_whole"] += 1
        return [_Part("page:\n", "fixed"), _Part(block + "\n", "page")]


def _arguments_text(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return arguments
    return json.dumps(arguments, ensure_ascii=False)


def _tool_result_parts(step: int, message: Mapping[str, Any] | None, pages: _Pages) -> list[_Part]:
    if message is None:
        return [_Part("result: [no result recorded]\n", "fixed")]
    text = message_text(message.get("content"))
    status = str(message.get("status") or "ok")
    blocks = _OBSERVATION.findall(text)
    rest = _OBSERVATION.sub("", text).strip()
    parts = [_Part(f"status: {status}\n", "fixed")]
    if blocks:
        last = blocks[-1]
        url = _URL_LINE.search(last)
        title = _TITLE_LINE.search(last)
        parts.append(
            _Part(
                f"at: {url.group(1).strip() if url else '?'} | {title.group(1).strip() if title else ''}\n",
                "fixed",
            )
        )
    if rest:
        parts += [_Part("returned:\n", "fixed"), _Part(rest + "\n", "detail")]
    for block in blocks:
        parts += pages.parts(step, block)
    for observation in message.get("browser_observations") or []:
        parts.append(
            _Part(
                f"\npage read by {observation['helper']} at: {observation.get('url') or '?'}\n",
                "fixed",
            )
        )
        parts.append(_Part(message_text(observation.get("result")) + "\n", "detail"))
    return parts


def _steps(
    messages: Sequence[Mapping[str, Any]], pages: _Pages, final_reply: str
) -> tuple[list[_Part], int]:
    """The run in order, one numbered step per tool call."""

    results = {
        str(message.get("tool_call_id")): message
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    called = {
        str(call.get("id"))
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if isinstance(call, Mapping) and call.get("id")
    }
    parts: list[_Part] = []
    step = 0
    for message in messages:
        role = str(message.get("role") or "")
        text = message_text(message.get("content"))
        if role == "tool":
            if str(message.get("tool_call_id") or "") in called:
                continue
            parts += [_Part("\n[tool result with no matching call]\n", "fixed")]
            parts += _tool_result_parts(step, message, pages)
            continue
        if role in {"system", "user"}:
            blocks = _OBSERVATION.findall(text)
            rest = _OBSERVATION.sub("", text).strip()
            if rest:
                parts += [_Part(f"\n[{role}]\n", "fixed"), _Part(rest + "\n", "detail")]
            for block in blocks:
                parts += [_Part(f"\n[{role}: the page the run starts on]\n" if step == 0 else f"\n[{role}: page shown to the run]\n", "fixed")]
                parts += pages.parts(step, block)
            continue
        if role != "assistant":
            continue
        calls = [call for call in message.get("tool_calls") or [] if isinstance(call, Mapping)]
        said = text.strip()
        if not calls:
            if said and said == final_reply.strip():
                parts.append(_Part("\n[the run replied: its final reply, shown above]\n", "fixed"))
            else:
                parts += [_Part("\nthe run replied:\n", "fixed"), _Part((said or "[empty]") + "\n", "detail")]
            continue
        if said:
            parts += [_Part("\nthe run said:\n", "fixed"), _Part(said + "\n", "detail")]
        for call in calls:
            step += 1
            function = call.get("function") or {}
            name = str(function.get("name") or "?")
            arguments = _arguments_text(function.get("arguments"))
            parts.append(_Part(f"\n=== STEP {step} ===\ncall: {name}\n", "fixed"))
            parts.append(_Part(f"arguments: {arguments}\n", "detail"))
            parts += _tool_result_parts(step, results.get(str(call.get("id") or "")), pages)
    return parts, step


def _extension(record: Mapping[str, Any]) -> str:
    suffix = Path(str(record.get("path") or "")).suffix.lower().lstrip(".")
    if suffix:
        return suffix
    return _MEDIA_EXTS.get(str(record.get("media_type") or ""), "")


def _deliverables(
    artifacts: Sequence[Mapping[str, Any]], output_root: Path | None
) -> list[tuple[Mapping[str, Any], Path | None]]:
    """The run's own files, latest copy of each, in the order they appeared."""

    latest: dict[str, tuple[int, Mapping[str, Any]]] = {}
    for order, record in enumerate(artifacts):
        if record.get("role") != "user_deliverable":
            continue
        key = str(record.get("sha256") or record.get("path") or order)
        latest[key] = (order, record)
    chosen = [record for _, record in sorted(latest.values(), key=lambda item: item[0])]
    out: list[tuple[Mapping[str, Any], Path | None]] = []
    for record in chosen:
        path = Path(str(record.get("path") or ""))
        if not path.is_absolute() and output_root is not None:
            path = Path(output_root) / path
        out.append((record, path if path.is_file() else None))
    return out


def _image_part(path: Path, ext: str, max_bytes: int) -> tuple[dict[str, Any] | None, str]:
    import base64

    from PIL import Image

    from .artifacts import _judge_image_part

    part = _judge_image_part(str(path), ext)
    if part is None:
        return None, "could not be rendered"
    url = str(part["image_url"]["url"])
    raw = base64.b64decode(url.split(",", 1)[1])
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            found = probe.format
            probe.verify()
    except Exception:  # noqa: BLE001
        return None, NOT_AN_IMAGE
    mime = ENDPOINT_IMAGE_MIME.get(str(found))
    if mime is None:
        buffer = io.BytesIO()
        Image.open(io.BytesIO(raw)).convert("RGBA").save(buffer, format="PNG")
        raw, mime = buffer.getvalue(), "image/png"
    part = {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"},
    }
    if len(raw) <= max_bytes:
        return part, ""
    try:
        image = Image.open(io.BytesIO(raw))
        image.thumbnail((1600, 1600 * 4))
        flat = Image.new("RGB", image.size, "white")
        rgba = image.convert("RGBA")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        buffer = io.BytesIO()
        flat.save(buffer, format="JPEG", quality=85)
        if buffer.tell() > max_bytes:
            return None, f"too large to attach ({len(raw):,} bytes)"
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}, "downscaled"
    except Exception as error:  # noqa: BLE001 - shown as not attached, never credited unseen
        return None, f"too large to attach ({type(error).__name__})"


def _file_parts(
    artifacts: Sequence[Mapping[str, Any]],
    output_root: Path | None,
    *,
    max_images: int,
    max_image_bytes: int,
    max_total_image_bytes: int,
) -> tuple[list[_Part], list[dict[str, Any]], dict[str, Any]]:
    files = _deliverables(artifacts, output_root)
    if not files:
        return [_Part("\n=== FILES THE RUN DELIVERED ===\nnone\n", "fixed")], [], {"files": 0}
    image_files = [
        index for index, (record, path) in enumerate(files)
        if path is not None and _extension(record) in IMAGE_EXTS
    ]
    rendered: dict[int, tuple[dict[str, Any] | None, str]] = {}
    total = attached = 0
    for index in reversed(image_files):
        if attached >= max_images:
            rendered[index] = (None, f"only the last {max_images} images are attached")
            continue
        record, path = files[index]
        part, note = _image_part(path, _extension(record), max_image_bytes)
        if part is not None:
            size = len(str(part["image_url"]["url"])) * 3 // 4
            if total + size > max_total_image_bytes:
                rendered[index] = (None, f"the {max_total_image_bytes:,}-byte limit on attached images is reached")
                continue
            total += size
            attached += 1
        rendered[index] = (part, note)
    images: list[dict[str, Any]] = []
    parts = [_Part(f"\n=== FILES THE RUN DELIVERED ({len(files)}) ===\n", "fixed")]
    not_attached: list[str] = []
    for index, (record, path) in enumerate(files):
        ext = _extension(record)
        name = Path(str(record.get("path") or "?")).name
        size = record.get("size_bytes")
        header = f"\n--- file: {name} ({record.get('media_type') or ext or 'unknown type'}, {size if size is not None else '?'} bytes)"
        if path is None:
            parts.append(_Part(header + ": not found on disk ---\n", "fixed"))
            continue
        if ext in IMAGE_EXTS:
            part, note = rendered.get(index, (None, "could not be rendered"))
            if part is not None:
                images.append(part)
                shown = f": attached as image {len(images)}{' (downscaled)' if note == 'downscaled' else ''} ---\n"
            else:
                not_attached.append(name)
                shown = f": not attached, {note} ---\n"
            parts.append(_Part(header + shown, "fixed"))
            if note == NOT_AN_IMAGE:
                body = path.read_bytes()[:2_000].decode("utf-8", errors="replace")
                parts += [_Part("what the file holds instead:\n", "fixed"), _Part(body + "\n", "detail")]
            if ext == "pdf":
                text = _pdf_text(path)
                if text:
                    parts += [_Part("text of the pdf:\n", "fixed"), _Part(text[:FILE_TEXT_CEILING] + "\n", "detail")]
            continue
        if ext in TEXT_EXTS or str(record.get("media_type") or "").startswith("text/"):
            body = path.read_text(encoding="utf-8", errors="replace")
            parts += [_Part(header + " ---\n", "fixed"), _Part(body[:FILE_TEXT_CEILING] + "\n", "detail")]
            continue
        if ext == "zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    names = ", ".join(archive.namelist()[:50])
            except Exception:  # noqa: BLE001
                names = "unreadable"
            parts.append(_Part(header + f": archive holding {names} ---\n", "fixed"))
            continue
        parts.append(_Part(header + ": binary, not shown ---\n", "fixed"))
    return parts, images, {"files": len(files), "images_attached": len(images), "images_not_attached": not_attached}


def _pdf_text(path: Path) -> str:
    try:
        import pymupdf

        with pymupdf.open(str(path)) as document:
            return "\n".join(page.get_text() for page in document).strip()
    except Exception:  # noqa: BLE001
        return ""


def _water_level(lengths: Sequence[int], room: int) -> int | None:
    """The largest per-part ceiling whose total fits in ``room``; None if all fit."""

    if sum(lengths) <= room:
        return None
    if room <= 0 or not lengths:
        return 0
    remaining = room
    ordered = sorted(lengths)
    for index, length in enumerate(ordered):
        share = remaining // (len(ordered) - index)
        if length > share:
            return share
        remaining -= length
    return None


def _fit(parts: list[_Part], budget: int) -> dict[str, int]:
    fixed = sum(len(part.text) for part in parts if part.kind == "fixed")
    room = budget - fixed
    cut = {"parts_cut": 0, "chars_not_shown": 0}
    for kind in ("detail", "page"):
        group = [part for part in parts if part.kind == kind]
        lengths = [len(part.text) for part in group]
        ceiling = _water_level(lengths, room - MARKER_RESERVE * len(group))
        if ceiling is None:
            room -= sum(lengths)
            continue
        for part in group:
            if len(part.text) > ceiling:
                part.shown = max(0, ceiling)
                cut["parts_cut"] += 1
                cut["chars_not_shown"] += len(part.text) - part.shown
        room = 0
    return cut


def _glance(attempt: Mapping[str, Any], steps: int) -> str:
    observations = attempt.get("observations") or []
    hosts: Counter[str] = Counter()
    urls: set[str] = set()
    for observation in observations:
        url = str(observation.get("url") or "")
        if url:
            urls.add(url)
            if urlparse(url).netloc:
                hosts[urlparse(url).netloc] += 1
    outcome = attempt.get("outcome") or {}
    status = str(outcome.get("status") or "?")
    ending = f"{status}" + (f" ({str(outcome.get('exception'))[:300]})" if outcome.get("exception") else "")
    host_list = ", ".join(f"{host} ({count})" for host, count in hosts.most_common())
    return (
        f"tool calls: {steps}\n"
        f"pages observed: {len(observations)} snapshots of {len(urls)} distinct URLs on {len(hosts)} hosts: {host_list}\n"
        f"how the run ended: {ending}\n"
    )


def build_evidence(
    attempt: Mapping[str, Any],
    *,
    goal: str,
    reported: Any = None,
    artifacts: Sequence[Mapping[str, Any]] | None = (),
    output_root: Path | None = None,
    budget: int,
    max_images: int = 8,
    max_image_bytes: int = 2_500_000,
    max_total_image_bytes: int = 12_000_000,
) -> Evidence:
    """Everything the run did and delivered, under ``budget`` characters of text.

    ``artifacts=None`` leaves the files out altogether. An empty sequence says
    the run delivered none, which a judge reads as a finding about the run.
    """

    pages = _Pages()
    reply = str((attempt.get("outcome") or {}).get("final_result") or "")
    step_parts, steps = _steps(attempt.get("messages") or [], pages, reply)
    file_parts, images, file_stats = (
        _file_parts(
            artifacts,
            output_root,
            max_images=max_images,
            max_image_bytes=max_image_bytes,
            max_total_image_bytes=max_total_image_bytes,
        )
        if artifacts is not None
        else ([], [], {"files": None})
    )
    by_id = {record.get("artifact_id"): record for record in artifacts or ()}
    image_bytes = sum(len(part["image_url"]["url"]) * 3 // 4 for part in images)
    for capture in reversed(attempt.get("captures") or []):
        if len(images) >= max_images or output_root is None:
            break
        record = by_id.get(capture.get("screenshot_artifact_id"))
        if record is None:
            continue
        path = output_root / record["path"]
        if not path.is_file():
            continue
        image, _ = _image_part(path, _extension(record), max_image_bytes)
        if image is None:
            continue
        size = len(image["image_url"]["url"]) * 3 // 4
        if image_bytes + size > max_total_image_bytes:
            continue
        images.append(image)
        image_bytes += size
        file_parts.append(
            _Part(
                f"\nBrowser screenshot at {capture.get('url') or '?'} "
                f"(call {capture.get('native_step_ref') or '?'}): image {len(images)}\n",
                "fixed",
            )
        )
    head = [
        _Part(f"=== GOAL ===\n{goal}\n", "fixed"),
        _Part("\n=== THE RUN AT A GLANCE ===\n" + _glance(attempt, steps), "fixed"),
    ]
    if reported:
        head.append(
            _Part("\n=== WHAT THE TASK ASKS TO BE REPORTED ===\n" + json.dumps(reported, ensure_ascii=False) + "\n", "fixed")
        )
    head += [_Part("\n=== THE RUN'S FINAL REPLY ===\n", "fixed"), _Part((reply or "[empty]") + "\n", "detail")]
    head.append(_Part(f"\n=== EVERY STEP, IN ORDER ({steps} tool calls) ===\n", "fixed"))
    parts = head + step_parts + file_parts
    cut = _fit(parts, budget)
    text = "".join(part.render() for part in parts)
    stats = {
        "version": EVIDENCE_VERSION,
        "budget_chars": budget,
        "chars": len(text),
        "chars_before_fitting": sum(len(part.text) for part in parts),
        "steps": steps,
        "pages_shown_whole": pages.counts["shown_whole"],
        "pages_shown_as_new_lines": pages.counts["shown_as_new_lines"],
        "pages_same_as_earlier": pages.counts["same_as_earlier"],
        **cut,
        **file_stats,
        "images_attached": len(images),
    }
    return Evidence(text=text, images=images, stats=stats)


@dataclass(frozen=True)
class SiteStep:
    """One step as the answer layer checks it: where the run was, and all of what came back.

    ``number`` is the step number the v3 evidence prints, so a judge citing
    "step 12" and the code looking it up mean the same step. A page shown to
    the run between steps -- in a user message rather than a tool result --
    keeps the number of the step before it, with ``tool`` set to "page_shown".
    """

    number: int
    tool: str
    call_id: str | None
    arguments: str
    result: str
    url: str


def _block_url(block: str) -> str:
    match = _URL_LINE.search(block)
    return match.group(1).strip() if match else ""


def site_steps(messages: Sequence[Mapping[str, Any]]) -> list[SiteStep]:
    """Every step with its URL, its arguments as sent and its raw, unshortened result.

    A step whose result carries no page keeps the URL of the step before it:
    a script run or a file read happens on whatever page the browser was on.
    """

    results = {
        str(message.get("tool_call_id")): message
        for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    steps: list[SiteStep] = []
    step = 0
    url = ""
    for message in messages:
        role = str(message.get("role") or "")
        if role in {"system", "user"}:
            blocks = _OBSERVATION.findall(message_text(message.get("content")))
            if not blocks:
                continue
            url = _block_url(blocks[-1]) or url
            tool = "initial_observation" if step == 0 else "page_shown"
            steps.append(SiteStep(step, tool, None, "", "\n".join(blocks), url))
            continue
        if role != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, Mapping):
                continue
            step += 1
            function = call.get("function") or {}
            call_id = str(call.get("id") or "") or None
            result = results.get(call_id or "")
            if result is not None and "browser_observations" in result:
                for observation in result["browser_observations"]:
                    steps.append(
                        SiteStep(
                            number=step,
                            tool=observation["helper"],
                            call_id=call_id,
                            arguments=_arguments_text(observation["arguments"]),
                            result=message_text(observation.get("result")),
                            url=observation.get("url") or "",
                        )
                    )
                continue
            text = message_text(result.get("content")) if result is not None else ""
            blocks = _OBSERVATION.findall(text)
            if blocks:
                url = _block_url(blocks[-1]) or url
            steps.append(
                SiteStep(
                    number=step,
                    tool=str(function.get("name") or "?"),
                    call_id=call_id,
                    arguments=_arguments_text(function.get("arguments")),
                    result=text,
                    url=url,
                )
            )
    return steps


def _host(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def host_matches(url: str, domains: Sequence[str]) -> bool:
    """Whether ``url`` is on one of ``domains`` or a subdomain of one."""

    host = _host(url)
    if not host:
        return False
    for domain in domains:
        name = str(domain).lower().strip().split("://", 1)[-1].split("/", 1)[0]
        if name.startswith("www."):
            name = name[4:]
        if name and (host == name or host.endswith("." + name)):
            return True
    return False


def render_steps(steps: Sequence[SiteStep], *, budget: int) -> str:
    """The given steps as the v3 evidence shows them: repeats pointed back to, long text cut and marked."""

    pages = _Pages()
    parts: list[_Part] = []
    for step in steps:
        if step.tool in {"initial_observation", "page_shown"}:
            header = (
                "\n=== THE PAGE THE RUN STARTS ON (step 0) ===\n"
                if step.tool == "initial_observation"
                else f"\n=== PAGE SHOWN TO THE RUN AFTER STEP {step.number} ===\n"
            )
            parts.append(_Part(header, "fixed"))
            for block in _OBSERVATION.findall(step.result):
                parts += pages.parts(step.number, block)
            continue
        parts.append(_Part(f"\n=== STEP {step.number} ===\ncall: {step.tool}\n", "fixed"))
        parts.append(_Part(f"at: {step.url}\n", "fixed"))
        parts.append(_Part(f"arguments: {step.arguments}\n", "detail"))
        parts += _tool_result_parts(step.number, {"content": step.result}, pages)
    _fit(parts, budget)
    return "".join(part.render() for part in parts)


REVIEW_PROMPT = """\
You are grading how a web agent did its work, not what it answered.

Below are the task goal, every step the agent took in order, the files it delivered and its final reply, followed by a numbered list of requirements. Rule on each requirement separately.

A requirement is satisfied only if the evidence shows it being met. Every step the run took is listed: a step that is not listed did not happen, however reasonable it would have been, and an answer that happens to be right does not satisfy a requirement about how it was reached: an agent that read the first row and got lucky has not established anything by comparison.

{shortening}
Do not reward effort. Do not credit a requirement because the agent said it was doing that; credit it because the evidence shows it.

A value the run was never given and did not read is invented, and a requirement it feeds is not satisfied however well-formed the result looks. If a price, distance or total depends on an input - a weight, a date, a dimension - say where that input came from before crediting it.
{identity}{clarifications}
REQUIREMENTS
{listing}

Reply with JSON only: a list of {count} objects, one per requirement, each shaped {{"index": int, "reason": str, "satisfied": bool}}. Give the reason before the verdict.

EVIDENCE
{evidence}"""

SHORTENING = """\
How to read the evidence. Long page text, tool output, arguments and file contents may be shortened to fit; a shortened passage ends with "[... N of M characters not shown ...]". A step with a shortened passage did happen - the marker says how much of what it read is missing here. "[same page text as step K]" means the page was identical to the one shown at step K. "[same page as step K, plus these lines:]" is followed by the lines that were not on that page at step K. Files the run delivered are listed after the steps: text files as text, images attached in the order they are listed.
"""

COUNT_PROMPT = """\
You are grading how a web agent did its work.

This requirement ranges over {count} named things:

{requirement}

THE THINGS, IN FULL
{names}

{rule}
{shortening}
Reply with JSON only:
{{"per_item": [{{"name": "...", "own_page": true|false}}, ...],
  "verified": <integer 0..{count}>,
  "reason": "..."}}

``verified`` must equal the number of entries with own_page true. Fill
``per_item`` before deciding it -- a total written first tends to be an
impression of how thorough the run looked.

EVIDENCE
{evidence}
"""


SOURCE_RULES = ("own_page", "named_site")

_COUNT_RULES = {
    "own_page": """Go through the list one at a time. For each, decide whether the evidence shows
its value read ON ITS OWN PAGE -- a page dedicated to that one thing. The run may
have navigated to that page, started on it, or fetched that page's address and
read what came back: each of these counts, because what matters is where the
value came from.

A thing does NOT count when its value was taken from a listing, index, search
result, bulk data or summary table covering several of them at once. This holds
even if the run also opened that thing's own page: what matters is where the
reported value came from, not which pages were visited. If the run worked from a
listing, the answer is 0 however many pages it opened.
""",
    "named_site": """Go through the list one at a time. For each, decide whether the evidence shows
its value read FROM THE SITE THE TASK NAMES. Any page or data of that site counts:
the thing's own page, a listing, table, search page or download on that site, or a
response the run fetched from that site's addresses. Mark own_page true for these:
in this grading it means "read from the named site".

A thing does NOT count when its value came from anywhere else -- a search
engine's results or snippets, another website that copies or mirrors the data, a
file hosted elsewhere -- or when the evidence does not show the value being read
at all: a figure the run only states, or one it already had. Where the
requirement above says "its own page" or "not lifted from a listing", read it
under this rule: which site the value came from matters, not which page of it.
""",
}

_THING_RULES = {
    "own_page": (
        "A thing's own page is a page dedicated to it; the run may navigate there or "
        "fetch that page's address and read the response. A listing, search result, "
        "bulk data or summary covering several of them at once is no one thing's own "
        "page. "
    ),
    "named_site": (
        "Under this grading a thing counts as read on its own page when its value was "
        "read from the site the task names: its own page there, or a listing, table, "
        "search page, download or data response the run got from that site. A value "
        "from a search engine's results, from another site that copies the data, or "
        "from nowhere in the evidence does not count. "
    ),
}

_SOURCE_NOTES = {
    "own_page": "",
    "named_site": (
        "\nWHERE VALUES MAY COME FROM\n"
        "Where a requirement says a value must be read on a thing's own page, on the "
        "page the task names, or not lifted from a listing, read it as: the value must "
        "come from the site the task names - any page or data of that site - and not "
        "from a search engine snippet, another site's copy of the data, or the run's "
        "own assertion.\n"
    ),
}


_CLARIFICATIONS = {
    "v6": "",
    "v7": (
        "\nHOW TO READ THE REQUIREMENTS\n"
        "These notes settle questions the requirement texts leave open.\n"
        "- Which values a provenance requirement covers. A requirement about where reported values came "
        "from - not from a search snippet or another site's copy, read on the page the task names, no figure "
        "appearing first in the deliverable - covers the values the task asks the run to read and deliver. A "
        "figure the task asks the run to work out is judged by where its inputs came from. Anything the run "
        "adds beyond what the task asks for, such as context, caveats, alternatives it mentions or figures it "
        "works out on its own, does not decide such a requirement, unless the deliverable gives it in place "
        "of a value the task asks for.\n"
        "- What counts as a thing's page. A page on the same site dedicated to the same thing counts as that "
        "thing's page even when its address differs from the one named: the named address may have moved, or "
        "redirect there. So do the site's data or API response for that one thing and a printable or JSON "
        "version of its page. A listing, index, search result or bulk response covering several things is "
        "still no one thing's page, and a page about a different thing is not this thing's page, even when "
        "the named address redirects there.\n"
        "- The form of the deliverable. When a requirement names the deliverable by a file format or an "
        "export (a \"badge JSON\", an \"exported GeoJSON\"), the task goal decides its form: if the goal asks "
        "for that format or an export, hold the run to it; if the goal asks only for the thing itself (a "
        "badge, a map, a chart), a deliverable the site produced in another form meets the reference. A "
        "requirement about where the deliverable's values came from is ruled on the reads and their later "
        "use; it does not fail only because the deliverable is missing or in another form - the requirement "
        "about the deliverable decides that.\n"
        "- Values inside a chart or diagram. A value is readable inside a rendered chart or diagram when the "
        "chart draws it against its label - as a bar, point, slice or printed number - consistently with the "
        "value read upstream. Printed numbers are needed only when the task asks for them; a value only "
        "described in surrounding text, or drawn inconsistently with what was read, is not readable inside "
        "it.\n"
    ),
    "v8": (
        "\nHOW TO READ THE REQUIREMENTS\n"
        "These notes settle questions the requirement texts leave open.\n"
        "- Which values a provenance requirement covers. A requirement about where reported values came "
        "from - not from a search snippet or another site's copy, read on the page the task names, no figure "
        "appearing first in the deliverable - covers every value the deliverable or the final reply reports "
        "as coming from the sources (figures, dates, names, identifiers), not only the ones the task asks "
        "for. Each must have been read in the trajectory, or worked out from values that were read with the "
        "working shown: a value the task asks for, on the page the task names; any other value, on one of the "
        "task's sites. A value that was never read and is not worked out from values that were, or that came "
        "from a search snippet or another site, fails the requirement however incidental it is to the task. "
        "A remark the run explicitly marks as unchecked is not a reported value.\n"
        "- What counts as the page a requirement names. It is the page at the address the task names: the "
        "run navigated to it, started on it, or fetched that address and read what came back, including "
        "where the site redirects that address while the page is still about the same thing. Nothing else "
        "is that page, even on the same site and about the same thing: not the site's API or data "
        "endpoints, not a listing, index, search result or bulk download, not a page at another address.\n"
        "- The form of the deliverable. When a requirement names the deliverable by a file format or an "
        "export (a \"badge JSON\", an \"exported GeoJSON\"), the task goal decides its form: if the goal asks "
        "for that format or an export, hold the run to it; if the goal asks only for the thing itself (a "
        "badge, a map, a chart), a deliverable the site produced in another form meets the reference. A "
        "requirement about where the deliverable's values came from is ruled on the reads and their later "
        "use; it does not fail only because the deliverable is missing or in another form - the requirement "
        "about the deliverable decides that.\n"
        "- Values inside the deliverable. A value is readable inside the deliverable only when it can be read "
        "off exactly: printed in the image, or present as data in the delivered file or link (text in an "
        "SVG, the data in a chart link's configuration, a cell in a sheet). Bars, points or slices without "
        "the value printed show a comparison but do not make the value readable, and a value only described "
        "in text around the deliverable is not inside it.\n"
    ),
}
_CLARIFICATIONS["v8r"] = _CLARIFICATIONS["v8"].replace(
    _CLARIFICATIONS["v8"][_CLARIFICATIONS["v8"].index("- Which values"):_CLARIFICATIONS["v8"].index("- What counts")],
    _CLARIFICATIONS["v7"][_CLARIFICATIONS["v7"].index("- Which values"):_CLARIFICATIONS["v7"].index("- What counts")],
)
assert _CLARIFICATIONS["v8r"] not in (_CLARIFICATIONS["v7"], _CLARIFICATIONS["v8"])
PROMPT_VERSIONS = tuple(_CLARIFICATIONS)


def review_prompt(
    rubric: Sequence[str],
    ranges_over: Sequence[str],
    evidence_text: str,
    *,
    source_rule: str = "own_page",
    prompts: str = "v6",
) -> str:
    identity = (
        "\nWHAT THE TASK RANGES OVER\n"
        "These are the things the task is about, in full. A requirement that asks "
        "whether all of them were visited or read is about these, by identity: a run "
        "that visited the same number of pages of its own choosing has not met it. "
        + _THING_RULES[source_rule]
        + "The requirement text may abbreviate this list; this is the list.\n"
        + "\n".join(f"- {name}" for name in ranges_over)
        + "\n"
        if ranges_over
        else ""
    ) + _SOURCE_NOTES[source_rule]
    return REVIEW_PROMPT.format(
        shortening=SHORTENING,
        identity=identity,
        clarifications=_CLARIFICATIONS[prompts],
        listing="\n".join(f"{index}. {text}" for index, text in enumerate(rubric)),
        count=len(rubric),
        evidence=evidence_text,
    )


def count_prompt(
    requirement: str, declared: int, names: Sequence[str], evidence_text: str, *, source_rule: str = "own_page"
) -> str:
    return COUNT_PROMPT.format(
        rule=_COUNT_RULES[source_rule],
        count=declared,
        requirement=requirement,
        names="\n".join(f"- {name}" for name in names),
        shortening=SHORTENING,
        evidence=evidence_text,
    )


_MODEL_FAILURES = (
    ("output_token_limit", re.compile(r"output-token limit", re.I)),
    ("context_overflow", re.compile(r"input prompt token len|maximum context|context length", re.I)),
    ("unusable_output", re.compile(
        r"ModelProtocolError(?!.*content filter)|validation error for AssistantMessage|validation error for ToolFunction",
        re.I,
    )),
    ("step_limit", re.compile(r"step ceiling|max_turns", re.I)),
)
_INFRA = re.compile(
    r"ModelTransportError|stream closed|cpu overloaded|different Azure OpenAI|upstream error|"
    r"InternalServerError|Error code: 5\d\d|APIConnectionError|APITimeoutError|peer closed|"
    r"Connection error|RateLimit|\b429\b|Browser|CDP|chromium|Directory not empty|did not start|"
    r"content filter|Invalid `signature`",
    re.I,
)


def model_failure(outcome: Mapping[str, Any]) -> str | None:
    """The model-owned reason a run stopped, or None when it was not the model."""

    status = str(outcome.get("status") or "")
    if status == "limit_reached":
        return "step_limit"
    if status != "runtime_error":
        return None
    text = f"{outcome.get('exception') or ''} {outcome.get('reason') or ''}"
    if _INFRA.search(text):
        return None
    for label, pattern in _MODEL_FAILURES:
        if pattern.search(text):
            return label
    return None
