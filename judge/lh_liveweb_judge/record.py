"""From a harness's step log to the record the judge reads, and a check of a record before judging.

The judge grades a *record* of an attempt: ``attempts.jsonl`` (``trajectory/v1``) and
``artifacts.jsonl`` (``artifact/v1``), beside the files they name. A harness does not have to
write those itself. It writes a step log -- one JSON object per attempt, one per line of
``steps.jsonl`` -- and ``convert_step_logs`` turns it into the record:

    {"task_id": "lh-042",
     "start": {"url": "https://...", "title": "...", "page_text": "..."},
     "steps": [
       {"tool": "navigate", "arguments": {"url": "https://..."},
        "returned": "Navigated", "url": "https://...", "title": "...", "page_text": "...",
        "screenshot": "screenshots/0001.png"}
     ],
     "final_reply": "...",
     "status": "completed",
     "files": [{"path": "files/volcanoes.geojson", "source": "filesystem"}]}

The README describes every field. Three things about a step decide how it is graded:

* ``url``, ``title`` and ``page_text`` are the page the browser was on after the call, as the agent
  was shown it, and ``returned`` is whatever else came back. In the record the page sits in the
  tool result as a ``<browser_observation>`` block (``page_block``), and the judge works out where
  the run was at each step, and whether the named site showed a value, from those blocks.
* ``kind`` is ``"browser"`` (the default), ``"script"`` for a call that runs code in the page, or
  ``"file"`` for one that reads or writes the agent's own files. What a script or a file tool
  returns is not the site showing a value. In the record such calls carry the tool names the judge
  knows (``lh_answer.SCRIPT_TOOLS``, ``lh_answer.FILE_TOOLS``).
* ``wrote`` is the text the call put into the page or a file. A value the agent wrote itself is no
  evidence that the site showed it. In the record it sits under an argument name the judge reads
  as written by the agent (``lh_answer._CONTENT_ARGUMENTS``).

``check_record`` says, without calling a model, what the judge will and will not be able to do
with each attempt of a record.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import lh_answer
from .benchmark import BenchmarkBundle
from .evidence_gate import check_required_evidence, compute_evidence
from .lh_evidence import SiteStep, host_matches, site_steps
from .validation import ProtocolValidationError, validate_schema

OUTCOME_STATUSES = ("completed", "limit_reached", "timeout", "blocked", "runtime_error", "cancelled")
KINDS = ("browser", "script", "file")
SCRIPT_TOOL = "evaluate"
_LOOKS_LIKE_SCRIPT = re.compile(r"(?i)script|(^|[^a-z])js($|[^a-z])|eval|exec|console|run_?code|python")
_LOOKS_LIKE_FILE = re.compile(r"(?i)file|(^|[^a-z])(write|read|save|upload|notes?|memory|todo)($|[^a-z])")
_LOCATORS = frozenset({
    "url", "selector", "xpath", "css", "ref", "element", "path", "file", "filename", "file_path", "name",
    "description", "reason", "explanation", "thought", "summary",
})
_MEDIA_TYPES = {
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
    ".json": "application/json",
    ".geojson": "application/geo+json",
    ".xml": "application/xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".zip": "application/zip",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


class StepLogError(ValueError):
    """A step log that cannot be turned into a record, with where and why."""


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _plain(text: str) -> str:
    """Text that cannot be mistaken for the start or end of a page block."""

    return text.replace("<browser_observation>", "<browser_observation_>").replace(
        "</browser_observation>", "</browser_observation_>"
    )


def page_block(url: str | None, title: str | None, page_text: str | None) -> str:
    """A page as the record carries it; see the module docstring."""

    lines = ["<browser_observation>", f"URL: {url or ''}", f"Title: {title or ''}"]
    body = _plain(_text(page_text)).strip("\n")
    if body:
        lines.append(body)
    lines.append("</browser_observation>")
    return "\n".join(lines)


def _inside(root: Path, relative: str, where: str) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise StepLogError(f"{where}: {relative!r} is outside the record's folder") from error
    if not path.is_file():
        raise StepLogError(f"{where}: no file at {relative!r} (paths are relative to {root})")
    return path


def _artifact(
    root: Path, relative: str, *, artifact_id: str, run_id: str, task_id: str, rollout_id: str,
    role: str, source: str, where: str,
) -> dict[str, Any]:
    path = _inside(root, relative, where)
    data = path.read_bytes()
    return {
        "schema_version": "artifact/v1",
        "artifact_id": artifact_id,
        "run_id": run_id,
        "task_id": task_id,
        "rollout_id": rollout_id,
        "path": Path(relative).as_posix(),
        "role": role,
        "source": source,
        "media_type": _MEDIA_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0],
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "produced_by": None,
        "metadata": {"name": path.name},
    }


def _judge_name(tool: str, kind: Any, *, wrote: bool, at: str) -> tuple[str, str]:
    """The name a call goes into the record under, and its kind."""

    known = "script" if tool in lh_answer.SCRIPT_TOOLS else "file" if tool in lh_answer.FILE_TOOLS else None
    if kind is None:
        return tool, known or "browser"
    if kind not in KINDS:
        raise StepLogError(f"{at}: kind must be one of {', '.join(KINDS)}, not {kind!r}")
    if kind == known:
        return tool, kind
    if known is not None:
        raise StepLogError(
            f"{at}: the judge reads a tool named {tool!r} as a {known} call; "
            f"record it under another name to mark it {kind!r}"
        )
    if kind == "script":
        return SCRIPT_TOOL, kind
    if kind == "file":
        return ("write_file" if wrote else "read_file"), kind
    return tool, kind


def _with_written(arguments: dict[str, Any], text: str, *, kind: str, name: str, at: str) -> dict[str, Any]:
    """``arguments`` with ``text`` under a name the judge reads as written by the agent, unless it already is."""

    if not text.strip():
        return arguments
    probe = SiteStep(0, name, None, json.dumps(arguments, ensure_ascii=False), "", "")
    if text.strip() in lh_answer._content_arguments(probe):
        return arguments
    preferred = {"script": "script", "file": "content"}.get(kind, "text")
    for key in (preferred, "text", "content", "value", "body"):
        if key not in arguments:
            return {**arguments, key: text}
    raise StepLogError(f"{at}: arguments already use every name `wrote` could go under")


def build_record(
    log: Mapping[str, Any], *, root: Path, run_id: str, goal: str | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One step log as an attempt and its artifacts."""

    task_id = log.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise StepLogError("task_id: a step log names the task it attempted")
    where = f"{task_id}"
    rollout_id = str(log.get("attempt_id") or f"{run_id}:{task_id}")
    steps = log.get("steps")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise StepLogError(f"{where}: steps must be a list, one entry per tool call")
    status = str(log.get("status") or "completed")
    if status not in OUTCOME_STATUSES:
        raise StepLogError(f"{where}: status must be one of {', '.join(OUTCOME_STATUSES)}, not {status!r}")
    harness = str(log.get("harness") or "unknown")
    ids = {"run_id": run_id, "task_id": task_id, "rollout_id": rollout_id}

    messages: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    captures: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    tools_used: list[str] = []

    def screenshot(relative: Any, ref: str, url: str | None, title: str | None, at: str) -> str | None:
        if not relative:
            return None
        artifact_id = f"{rollout_id}:screenshot:{len(captures)}"
        artifacts.append(
            _artifact(root, str(relative), artifact_id=artifact_id, role="observation_evidence", source=harness,
                      where=f"{at}.screenshot", **ids)
        )
        captures.append({
            "step_index": len(messages), "native_step_ref": ref, "url": url, "title": title,
            "screenshot_index": None, "screenshot_artifact_id": artifact_id,
            "requested_fields": ["observation.screenshot"],
        })
        return artifact_id

    def observe(ref: str, url: str | None, title: str | None, shot: str | None) -> None:
        observations.append({
            "step_index": len(messages), "native_step_ref": ref, "url": url, "title": title,
            "screenshot_index": None, "screenshot_artifact_id": shot,
        })

    if log.get("system"):
        messages.append({"role": "system", "content": _plain(_text(log["system"]))})
    task_text = log.get("goal") or goal
    if task_text:
        messages.append({"role": "user", "content": _plain(_text(task_text))})
    start = log.get("start")
    if isinstance(start, Mapping) and start.get("url"):
        url, title = str(start["url"]), start.get("title")
        shot = screenshot(start.get("screenshot"), "initial_observation", url, title, f"{where}: start")
        observe("initial_observation", url, title, shot)
        messages.append({"role": "user", "content": page_block(url, title, start.get("page_text"))})

    for number, step in enumerate(steps, start=1):
        at = f"{where}: step {number}"
        if not isinstance(step, Mapping):
            raise StepLogError(f"{at}: a step is an object")
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool:
            raise StepLogError(f"{at}: tool is the name of the tool the agent called")
        arguments = step.get("arguments")
        if arguments is None:
            arguments = {}
        elif isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except ValueError:
                parsed = None
            arguments = parsed if isinstance(parsed, dict) else {"input": arguments}
        elif not isinstance(arguments, Mapping):
            raise StepLogError(f"{at}: arguments must be an object")
        call_id = f"call-{number:04d}"
        arguments = dict(arguments)
        name, kind = _judge_name(tool, step.get("kind"), wrote=step.get("wrote") is not None, at=at)
        if step.get("wrote") is not None:
            arguments = _with_written(arguments, _text(step["wrote"]), kind=kind, name=name, at=at)
        if name not in tools_used:
            tools_used.append(name)
        messages.append({
            "role": "assistant",
            "content": _plain(_text(step.get("said"))),
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
        })
        content = _plain(_text(step.get("returned"))).strip()
        url = str(step["url"]) if step.get("url") else None
        if url or step.get("page_text") or step.get("screenshot"):
            title = step.get("title")
            shot = screenshot(step.get("screenshot"), call_id, url, title, at)
            observe(call_id, url, title, shot)
            block = page_block(url, title, step.get("page_text"))
            content = f"{content}\n\n{block}" if content else block
        result = {"role": "tool", "tool_call_id": call_id, "name": name, "status": str(step.get("status") or "ok"),
                  "content": content}
        if name != tool:
            result["name_in_harness"] = tool
        messages.append(result)

    final_reply = _text(log.get("final_reply"))
    if final_reply:
        messages.append({"role": "assistant", "content": _plain(final_reply)})

    for index, entry in enumerate(log.get("files") or []):
        relative = entry.get("path") if isinstance(entry, Mapping) else entry
        if not isinstance(relative, str) or not relative:
            raise StepLogError(f"{where}: files[{index}] needs a path")
        source = str(entry.get("source") or "filesystem") if isinstance(entry, Mapping) else "filesystem"
        artifacts.append(
            _artifact(root, relative, artifact_id=f"{rollout_id}:file:{index}", role="user_deliverable",
                      source=source, where=f"{where}: files[{index}]", **ids)
        )

    declared = log.get("tools")
    tools = list(declared) if isinstance(declared, Sequence) and not isinstance(declared, (str, bytes)) and declared else [
        {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}} for name in tools_used
    ]
    attempt: dict[str, Any] = {
        "schema_version": "trajectory/v1",
        **ids,
        "messages": messages,
        "tools": tools,
        "observations": observations,
        "captures": captures,
        "artifact_refs": [artifact["artifact_id"] for artifact in artifacts],
        "evidence": {"protocol": "attempt-evidence/v1", "coverage": {}},
        "outcome": {
            "status": status,
            "reason": log.get("reason"),
            "final_result": final_reply,
            "self_reported_success": None,
            "errors": [],
            "exception": _text(log.get("error")) or None,
        },
        "metadata": {
            "capture": {"observation": "step_log", "screenshots": "per_step" if captures else "none"},
            "provenance": {"runner": harness, "model": log.get("model"), "converted_from": "step-log/v1"},
        },
    }
    attempt["evidence"] = compute_evidence(attempt, artifacts, output_root=root)
    validate_schema(attempt, "trajectory.schema.json")
    for artifact in artifacts:
        validate_schema(artifact, "artifact.schema.json")
    return attempt, artifacts


def convert_step_logs(
    logs: Sequence[Mapping[str, Any]], *, root: Path, run_id: str, bundle: BenchmarkBundle | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every step log of a file as attempts and artifacts; with ``bundle``, task ids are checked."""

    attempts: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, log in enumerate(logs, start=1):
        if not isinstance(log, Mapping):
            raise StepLogError(f"line {index}: a step log is an object")
        goal = None
        if bundle is not None:
            case = bundle.cases_by_task_id.get(str(log.get("task_id")))
            if case is None:
                raise StepLogError(f"line {index}: task_id {log.get('task_id')!r} is not in the benchmark")
            goal = str(case["task"]["goal"])
        attempt, files = build_record(log, root=root, run_id=run_id, goal=goal)
        if attempt["rollout_id"] in seen:
            raise StepLogError(
                f"line {index}: a second attempt named {attempt['rollout_id']!r}; give each its own attempt_id"
            )
        seen.add(attempt["rollout_id"])
        attempts.append(attempt)
        artifacts.extend(files)
    return attempts, artifacts


def check_record(
    bundle: BenchmarkBundle,
    attempts: Sequence[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    *,
    output_root: Path,
) -> list[dict[str, Any]]:
    """What the judge will and will not be able to do with each attempt. No judge model is called.

    One entry per attempt: ``errors`` are what stops the attempt being judged at all, and
    ``warnings`` are what will cost it credit for a reason that is the record's, not the agent's.
    """

    from .artifacts import file_artifact_coverage, load_artifact_manifest, write_artifact_manifest
    from .protocol import JudgeInput
    from .scoring import score_artifact

    import tempfile

    by_attempt: dict[tuple[Any, Any], list[Mapping[str, Any]]] = {}
    for artifact in artifacts:
        by_attempt.setdefault((artifact.get("run_id"), artifact.get("task_id")), []).append(artifact)
    seen: Counter[str] = Counter(str(attempt.get("rollout_id")) for attempt in attempts)
    reports: list[dict[str, Any]] = []
    for attempt in attempts:
        errors: list[str] = []
        warnings: list[str] = []
        rollout_id = attempt.get("rollout_id")
        report: dict[str, Any] = {
            "task_id": attempt.get("task_id"), "rollout_id": rollout_id, "errors": errors, "warnings": warnings,
        }
        reports.append(report)
        if seen[str(rollout_id)] > 1:
            errors.append(f"rollout_id {rollout_id!r} is used by {seen[str(rollout_id)]} attempts; it must be unique")
        try:
            validate_schema(dict(attempt), "trajectory.schema.json")
        except ProtocolValidationError as error:
            errors.append(f"not a trajectory/v1 record: {error}")
            continue
        own = [
            artifact for artifact in by_attempt.get((attempt.get("run_id"), attempt.get("task_id")), [])
            if artifact.get("rollout_id") in (None, rollout_id)
        ]
        for artifact in own:
            try:
                validate_schema(dict(artifact), "artifact.schema.json")
            except ProtocolValidationError as error:
                errors.append(f"artifact {artifact.get('artifact_id')!r} is not an artifact/v1 record: {error}")
        case = bundle.cases_by_task_id.get(str(attempt.get("task_id")))
        if case is None:
            errors.append(f"task_id {attempt.get('task_id')!r} is not in the benchmark")
            continue
        if errors:
            continue

        verified = dict(attempt)
        verified["evidence"] = compute_evidence(verified, list(own), output_root=output_root)
        gate = check_required_evidence(dict(bundle.definition), verified)
        coverage = verified["evidence"]["coverage"]
        judged = all((coverage.get(name) or {}).get("status") == "partial" for name in gate.missing)
        for name in gate.missing:
            record = coverage.get(name) or {}
            observed, wanted = record.get("observed", 0), record.get("expected", 0)
            what = {
                "observation.url": "pages shown to the agent are recorded with their URL",
                "tool.call": "tool calls are well formed (an id, a name, arguments as an object)",
                "tool.result": "tool calls have a result",
            }.get(name, name)
            without = record.get("missing_refs") or []
            line = (
                f"{name}: {observed} of {wanted} {what}" if wanted
                else f"{name}: the record holds none, so nothing shows that {what}"
            ) + (f"; the first without: {without[:3]}" if without else "")
            if judged:
                warnings.append(line + ". The attempt is judged, and its verdict notes the gap.")
            else:
                errors.append(line)
        if gate.missing and not judged:
            errors.append(
                "with required evidence wholly missing the attempt is not judged -- or, if the run "
                "stopped through the model's own fault, it is graded as a failure"
            )

        steps = site_steps(attempt.get("messages") or [])
        calls = [step for step in steps if step.tool not in {"initial_observation", "page_shown"}]
        located = [step for step in calls if step.url]
        report["tool_calls"] = len(calls)
        report["tool_calls_with_a_page_url"] = len(located)

        script_like: Counter[str] = Counter()
        file_like: Counter[str] = Counter()
        unread: Counter[str] = Counter()
        for message in attempt.get("messages") or []:
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {} if isinstance(call, Mapping) else {}
                tool = str(function.get("name") or "")
                if tool in lh_answer.SCRIPT_TOOLS or tool in lh_answer.FILE_TOOLS:
                    continue
                if _LOOKS_LIKE_SCRIPT.search(tool):
                    script_like[tool] += 1
                elif _LOOKS_LIKE_FILE.search(tool):
                    file_like[tool] += 1
                arguments = function.get("arguments")
                if not isinstance(arguments, Mapping):
                    continue
                read = lh_answer._content_arguments(
                    SiteStep(0, tool, None, json.dumps(arguments, ensure_ascii=False), "", "")
                )
                for name, value in arguments.items():
                    key = str(name).lower()
                    if (
                        isinstance(value, str) and len(value) >= 40 and value.strip() not in read
                        and key not in lh_answer._CONTENT_ARGUMENTS and key not in _LOCATORS
                    ):
                        unread[f"{tool}.{name}"] += 1
        if script_like:
            warnings.append(
                f"tools named like script tools are recorded as ordinary browser calls: {sorted(script_like)}. "
                "What a script returns is graded differently from what a page shows; if one of them runs code "
                "in the page, give its steps kind \"script\" in the step log."
            )
        if file_like:
            warnings.append(
                f"tools named like file tools are recorded as ordinary browser calls: {sorted(file_like)}. "
                "A step that returns the agent's own file is not the site showing a value; if one of them reads "
                "or writes the agent's files, give its steps kind \"file\" in the step log."
            )
        if unread:
            warnings.append(
                f"long text is passed under argument names the judge does not read as written by the agent: "
                f"{sorted(unread)}. If it is text the agent typed, a script it ran or contents it wrote, give it "
                "as \"wrote\" in the step log."
            )
        judge_data = case.get("judge_data") or {}
        key = judge_data.get("answer_key")
        if isinstance(key, Mapping) and key.get("source_domains"):
            domains = [str(domain) for domain in key["source_domains"]]
            on_site = [step for step in located if host_matches(step.url, domains)]
            report["tool_calls_on_the_named_site"] = len(on_site)
            if calls and not on_site:
                warnings.append(
                    f"no step is on {', '.join(domains)}, the site the task names: a value that needs "
                    "the trajectory to back it will find no evidence"
                )
        if calls and not located:
            warnings.append("no step says which page it was on; the judge cannot tell where anything was read")

        expected = list(judge_data.get("expected_artifacts") or [])
        deliverables = [artifact for artifact in own if artifact.get("role") == "user_deliverable"]
        report["files_delivered"] = [str(artifact.get("path")) for artifact in deliverables]
        if expected:
            with tempfile.TemporaryDirectory(prefix="lh-liveweb-check-") as directory:
                run_dir = Path(directory)
                write_artifact_manifest(
                    run_dir, dict(verified),
                    JudgeInput(case=case, attempt=verified, artifacts=tuple(own), output_root=output_root),
                )
                graded = score_artifact(
                    file_artifact_coverage(
                        expected, None, None, None,
                        manifest=load_artifact_manifest(run_dir, str(attempt["task_id"])),
                        artifact_binding=judge_data.get("artifact_binding"),
                        gold_values={},
                    )
                )
            report["artifact_layer_passes"] = graded.get("passed")
            if graded.get("passed") is False:
                warnings.append(
                    f"the task declares a deliverable of type {', '.join(expected)} and the record holds none that "
                    "counts: the attempt fails on the artifact layer. A file must be listed in artifacts.jsonl as "
                    "a user_deliverable, be named in the attempt's artifact_refs, exist under the record's folder "
                    "and not be empty."
                )
        outcome = attempt.get("outcome") or {}
        report["ended"] = outcome.get("status")
        if not str(outcome.get("final_result") or "").strip():
            warnings.append("the final reply is empty")
    return reports
