from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

from .protocol import Judge, JudgeInput
from .validation import validate_schema
from .evidence_gate import check_required_evidence, compute_evidence

from .benchmark import BenchmarkBundle


def _widen_default_executor(concurrency: int) -> None:
    """Let ``--concurrency`` mean what it says.

    A judge does blocking HTTP and reaches the event loop through ``asyncio.to_thread``, which
    uses the loop's default executor. That executor defaults to ``min(32, cpu_count + 4)``
    threads, so a larger setting would queue for those.
    """

    loop = asyncio.get_running_loop()
    if getattr(loop, "_default_executor", None) is not None:
        return
    loop.set_default_executor(
        ThreadPoolExecutor(
            max_workers=max(32, concurrency + 8),
            thread_name_prefix="judge",
        )
    )


async def evaluate_attempts(
    bundle: BenchmarkBundle,
    attempts: list[dict[str, Any]],
    judge: Judge,
    *,
    artifacts: list[dict[str, Any]],
    output_root: Path,
    judge_run_id: str,
    concurrency: int = 1,
    on_completed: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate canonical Attempts concurrently while preserving input order."""

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    _widen_default_executor(concurrency)
    artifact_index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for artifact in artifacts:
        try:
            key = (artifact["run_id"], artifact["task_id"])
        except KeyError as exc:
            raise ValueError(f"Artifact is missing {exc.args[0]!r}") from exc
        artifact_index[key].append(artifact)

    rollout_ids = [attempt.get("rollout_id") for attempt in attempts]
    if any(
        not isinstance(rollout_id, str) or not rollout_id for rollout_id in rollout_ids
    ):
        raise ValueError("Every Attempt must have a non-empty rollout_id")
    if len(rollout_ids) != len(set(rollout_ids)):
        raise ValueError("Attempt rollout_id values must be unique")

    semaphore = asyncio.Semaphore(concurrency)

    async def evaluate(attempt: dict[str, Any]) -> dict[str, Any]:
        rollout_id = attempt["rollout_id"]
        key = (attempt.get("run_id"), attempt.get("task_id"))
        matching = [
            artifact
            for artifact in artifact_index.get(key, [])
            if artifact.get("rollout_id") in (None, rollout_id)
        ]
        async with semaphore:
            verdict = await evaluate_attempt(
                bundle,
                attempt,
                judge,
                artifacts=matching,
                output_root=output_root,
                judge_run_id=judge_run_id,
            )
        if on_completed is not None:
            on_completed()
        return verdict

    return list(await asyncio.gather(*(evaluate(attempt) for attempt in attempts)))


async def evaluate_attempt(
    bundle: BenchmarkBundle,
    attempt: dict[str, Any],
    judge: Judge,
    *,
    artifacts: list[dict[str, Any]],
    output_root: Path,
    judge_run_id: str,
) -> dict[str, Any]:
    """Apply the common evidence gate, then invoke one benchmark Judge."""

    validate_schema(attempt, "trajectory.schema.json")
    artifact_ids = [artifact.get("artifact_id") for artifact in artifacts]
    if len(artifact_ids) != len(set(artifact_ids)):
        raise ValueError("Artifact IDs must be unique within an Attempt")
    for artifact in artifacts:
        validate_schema(artifact, "artifact.schema.json")
    verified_attempt = deepcopy(attempt)
    verified_attempt["evidence"] = compute_evidence(
        verified_attempt, artifacts, output_root=output_root
    )
    task_id = verified_attempt.get("task_id")
    if task_id not in bundle.cases_by_task_id:
        raise ValueError(f"Attempt task_id is not in benchmark: {task_id!r}")
    case = bundle.cases_by_task_id[task_id]
    gate = check_required_evidence(dict(bundle.definition), verified_attempt)
    base = {
        "schema_version": "benchmark-verdict/v1",
        "benchmark_id": bundle.definition["benchmark_id"],
        "benchmark_version": bundle.definition["version"],
        "task_id": task_id,
        "rollout_id": attempt["rollout_id"],
        "judge_run_id": judge_run_id,
    }
    not_judged = {
        **base,
        "judge_status": "not_judged",
        "reason": f"missing required evidence: {', '.join(gate.missing)}",
        "outcome": None,
        "final_success": None,
        "scores": {},
        "evidence_refs": [],
        "details": {"missing_evidence": list(gate.missing)},
    }
    ungated = not gate.should_invoke_judge and bool(
        getattr(judge, "judges_ungated_attempts", False)
    )
    if not gate.should_invoke_judge and not ungated:
        verdict = not_judged
    else:
        try:
            result = dict(
                await judge.evaluate(
                    JudgeInput(
                        case=case,
                        attempt=verified_attempt,
                        artifacts=tuple(artifacts),
                        output_root=output_root,
                        missing_evidence=tuple(gate.missing) if ungated else (),
                    )
                )
            )
            if ungated and result.get("outcome") == "not_judged":
                verdict = not_judged
                validate_schema(verdict, "benchmark_verdict.schema.json")
                return verdict
            verdict = {
                **base,
                "judge_status": "completed",
                "reason": result.pop("reason", None),
                "outcome": result.pop("outcome"),
                "final_success": result.pop("final_success"),
                "scores": result.pop("scores", {}),
                "evidence_refs": result.pop("evidence_refs", []),
                "details": {
                    "degraded_evidence": list(gate.missing),
                    **result.pop("details", {}),
                    **result,
                },
            }
        except Exception as error:
            verdict = {
                **base,
                "judge_status": "judge_error",
                "reason": f"{type(error).__name__}: {error}",
                "outcome": None,
                "final_success": None,
                "scores": {},
                "evidence_refs": [],
                "details": {"degraded_evidence": list(gate.missing)},
            }
    validate_schema(verdict, "benchmark_verdict.schema.json")
    return verdict
