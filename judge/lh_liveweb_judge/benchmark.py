"""Load the LH-LiveWeb folder: its tasks, their judge data and the judge's settings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from .validation import ProtocolValidationError

REQUIRED_EVIDENCE = ("observation.url", "tool.call", "tool.result")


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProtocolValidationError(f"Missing benchmark file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ProtocolValidationError(f"{path}:{exc.lineno}: invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ProtocolValidationError(f"{path}: expected a JSON object")
    return value


@dataclass(frozen=True, slots=True)
class BenchmarkBundle:
    root: Path
    definition: Mapping[str, Any]
    cases: tuple[Mapping[str, Any], ...]
    cases_by_task_id: Mapping[str, Mapping[str, Any]]
    judge_config: Mapping[str, Any] | None


def canonical_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """One line of ``cases.jsonl`` as the judge reads it."""

    task = case["task"]
    return {
        "schema_version": "benchmark-case/v1",
        "task": {
            "task_id": case["task_id"],
            "goal": task["goal"],
            "start_url": task["start_url"],
            "allowed_domains": list(task["allowed_domains"]),
            "max_steps": task["max_steps"],
            "metadata": {"categories": list(task.get("categories") or [])},
        },
        "judge_data": dict(case["judge_data"]),
    }


def load_benchmark(root: str | Path) -> BenchmarkBundle:
    root = Path(root).resolve()
    release = _load_object(root / "benchmark.json")
    for name in ("benchmark_id", "version"):
        if not isinstance(release.get(name), str) or not release[name]:
            raise ProtocolValidationError(f"{root / 'benchmark.json'}: {name!r} must be a non-empty string")
    schema = _load_object(root / "cases.schema.json")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    cases_path = root / "cases.jsonl"
    cases: list[Mapping[str, Any]] = []
    by_id: dict[str, Mapping[str, Any]] = {}
    try:
        file = cases_path.open(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ProtocolValidationError(f"Missing benchmark file: {cases_path}") from exc
    with file:
        for line_number, raw_line in enumerate(file, start=1):
            if not raw_line.strip():
                continue
            try:
                case = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ProtocolValidationError(f"{cases_path}:{line_number}: invalid JSON: {exc.msg}") from exc
            errors = sorted(validator.iter_errors(case), key=lambda item: list(item.path))
            if errors:
                location = ".".join(str(part) for part in errors[0].path) or "$"
                raise ProtocolValidationError(f"{cases_path}:{line_number}:{location}: {errors[0].message}")
            task_id = case["task_id"]
            if task_id in by_id:
                raise ProtocolValidationError(f"{cases_path}: duplicate task_id {task_id!r}")
            frozen = MappingProxyType(canonical_case(case))
            cases.append(frozen)
            by_id[task_id] = frozen
    if not cases:
        raise ProtocolValidationError(f"{cases_path}: benchmark has no cases")

    frozen_cases = tuple(cases)
    definition = {
        "benchmark_id": release["benchmark_id"],
        "version": release["version"],
        "evidence_protocol": "attempt-evidence/v1",
        "required_evidence": list(REQUIRED_EVIDENCE),
        "on_missing_evidence": "not_judged",
    }
    return BenchmarkBundle(
        root=root,
        definition=MappingProxyType(definition),
        cases=frozen_cases,
        cases_by_task_id=MappingProxyType(by_id),
        judge_config=MappingProxyType(_load_object(root / "judge_config.json")),
    )
