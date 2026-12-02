from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .validation import ProtocolValidationError, validate_schema

EVIDENCE_PROTOCOL = "attempt-evidence/v1"
EVIDENCE_KEYS = (
    "observation.url",
    "observation.screenshot",
    "observation.html",
    "observation.dom",
    "tool.call",
    "tool.result",
    "artifact.reference",
    "artifact.integrity",
)


def _coverage(
    observed: int, expected: int, missing: list[str | int], *, empty_ok: bool
) -> dict[str, Any]:
    if expected == 0:
        status = "complete" if empty_ok else "not_applicable"
    elif observed == expected:
        status = "complete"
    elif observed == 0:
        status = "missing"
    else:
        status = "partial"
    value: dict[str, Any] = {
        "status": status,
        "observed": observed,
        "expected": expected,
    }
    if missing:
        value["missing_refs"] = missing
    return value


def _safe_path(root: Path, relative: str) -> Path | None:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _artifact_integrity(artifact: dict[str, Any], root: Path) -> bool:
    path = _safe_path(root, str(artifact.get("path") or ""))
    if path is None or not path.is_file():
        return False
    size = artifact.get("size_bytes")
    if size is not None and path.stat().st_size != size:
        return False
    expected_hash = artifact.get("sha256")
    if expected_hash is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_hash:
            return False
    return True


def _tool_coverage(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    calls: list[tuple[int, str | None, bool]] = []
    result_ids = {
        message.get("tool_call_id")
        for message in messages
        if message.get("role") == "tool"
        and isinstance(message.get("tool_call_id"), str)
    }
    for message_index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            valid = (
                isinstance(call, dict)
                and isinstance(call.get("id"), str)
                and bool(call["id"])
                and isinstance(function, dict)
                and isinstance(function.get("name"), str)
                and bool(function["name"])
                and isinstance(function.get("arguments"), dict)
            )
            calls.append(
                (
                    message_index,
                    call.get("id") if isinstance(call, dict) else None,
                    valid,
                )
            )

    invalid_calls = [
        call_id or f"message[{index}]" for index, call_id, valid in calls if not valid
    ]
    call_record = _coverage(
        len(calls) - len(invalid_calls), len(calls), invalid_calls, empty_ok=False
    )

    expected_results: list[str] = []
    for _message_index, call_id, valid in calls:
        if not valid or call_id is None:
            continue
        expected_results.append(call_id)
    missing_results = [
        call_id for call_id in expected_results if call_id not in result_ids
    ]
    result_record = _coverage(
        len(expected_results) - len(missing_results),
        len(expected_results),
        missing_results,
        empty_ok=True,
    )
    return call_record, result_record


def compute_evidence(
    attempt: dict[str, Any],
    artifacts: list[dict[str, Any]],
    *,
    output_root: Path,
) -> dict[str, Any]:
    """Compute the public evidence index from actual canonical records and files."""

    observations = attempt.get("observations") or []
    captures = attempt.get("captures") or []
    images = attempt.get("image") or []
    artifact_by_id = {artifact.get("artifact_id"): artifact for artifact in artifacts}

    def valid_attempt_artifact(ref: Any) -> bool:
        artifact = artifact_by_id.get(ref)
        return bool(
            artifact
            and ref in (attempt.get("artifact_refs") or [])
            and artifact.get("run_id") == attempt.get("run_id")
            and artifact.get("task_id") == attempt.get("task_id")
            and artifact.get("rollout_id") == attempt.get("rollout_id")
            and _artifact_integrity(artifact, output_root)
        )

    missing_urls = [
        obs.get("step_index", index)
        for index, obs in enumerate(observations)
        if not obs.get("url")
    ]
    url_record = _coverage(
        len(observations) - len(missing_urls),
        len(observations),
        missing_urls,
        empty_ok=False,
    )

    background_screenshots = [
        capture
        for capture in captures
        if capture.get("screenshot_artifact_id")
        or "observation.screenshot" in (capture.get("requested_fields") or [])
    ]
    screenshot_sources = background_screenshots or observations
    missing_screenshots: list[str | int] = []
    for index, observation in enumerate(screenshot_sources):
        screenshot_index = observation.get("screenshot_index")
        screenshot_artifact_id = observation.get("screenshot_artifact_id")
        image_exists = False
        if isinstance(screenshot_index, int) and 0 <= screenshot_index < len(images):
            path = _safe_path(output_root, images[screenshot_index])
            image_exists = bool(path and path.is_file())
        artifact_exists = valid_attempt_artifact(screenshot_artifact_id)
        if not image_exists and not artifact_exists:
            missing_screenshots.append(observation.get("step_index", index))
    screenshot_record = _coverage(
        len(screenshot_sources) - len(missing_screenshots),
        len(screenshot_sources),
        missing_screenshots,
        empty_ok=False,
    )

    def observation_artifacts(field: str) -> dict[str, Any]:
        refs = [obs.get(field) for obs in [*observations, *captures] if obs.get(field)]
        missing = [str(ref) for ref in refs if not valid_attempt_artifact(ref)]
        return _coverage(len(refs) - len(missing), len(refs), missing, empty_ok=False)

    call_record, result_record = _tool_coverage(attempt.get("messages") or [])
    refs = list(attempt.get("artifact_refs") or [])
    missing_refs = [ref for ref in refs if ref not in artifact_by_id]
    reference_record = _coverage(
        len(refs) - len(missing_refs), len(refs), missing_refs, empty_ok=False
    )
    invalid_artifacts = [
        ref
        for ref in refs
        if ref not in missing_refs
        and not _artifact_integrity(artifact_by_id[ref], output_root)
    ]
    integrity_record = _coverage(
        len(refs) - len(missing_refs) - len(invalid_artifacts),
        len(refs),
        missing_refs + invalid_artifacts,
        empty_ok=False,
    )

    evidence = {
        "protocol": EVIDENCE_PROTOCOL,
        "coverage": {
            "observation.url": url_record,
            "observation.screenshot": screenshot_record,
            "observation.html": observation_artifacts("html_artifact_id"),
            "observation.dom": observation_artifacts("dom_artifact_id"),
            "tool.call": call_record,
            "tool.result": result_record,
            "artifact.reference": reference_record,
            "artifact.integrity": integrity_record,
        },
    }
    validate_schema(evidence, "attempt_evidence.schema.json")
    return evidence


@dataclass(frozen=True, slots=True)
class EvidenceGateResult:
    status: str
    missing: tuple[str, ...]
    degraded_judging_allowed: bool

    @property
    def should_invoke_judge(self) -> bool:
        return self.status == "complete" or self.degraded_judging_allowed


def check_required_evidence(
    benchmark: dict[str, Any], attempt: dict[str, Any]
) -> EvidenceGateResult:
    if benchmark.get("evidence_protocol") != EVIDENCE_PROTOCOL:
        raise ProtocolValidationError(
            f"Unsupported evidence protocol: {benchmark.get('evidence_protocol')!r}"
        )
    coverage = (attempt.get("evidence") or {}).get("coverage") or {}
    required = benchmark.get("required_evidence") or []
    missing = tuple(
        key for key in required if (coverage.get(key) or {}).get("status") != "complete"
    )
    policy = benchmark.get("on_missing_evidence", "not_judged")
    screenshot_record = coverage.get("observation.screenshot") or {}
    partial_screenshots_allowed = bool(
        policy == "allow_partial_screenshots"
        and missing == ("observation.screenshot",)
        and screenshot_record.get("status") == "partial"
        and isinstance(screenshot_record.get("observed"), int)
        and not isinstance(screenshot_record.get("observed"), bool)
        and screenshot_record["observed"] > 0
    )
    return EvidenceGateResult(
        status="complete" if not missing else "missing",
        missing=missing,
        degraded_judging_allowed=bool(
            missing and (policy == "allow_degraded" or partial_screenshots_allowed)
        ),
    )
