"""Grade a browsing attempt on its deliverable, on how the work was done, and on its values.

Each of the three layers misses something the other two catch.

*Artifact* asks whether a declared file really exists. A judge model reads a trajectory and can
be talked into believing a download that never happened; a file either is there or is not. It is
the only layer that can fail an attempt on its own.

*Process* asks how the work was done: were the values read on the pages the task names, was the
deliverable built from them. A judge model rules on each requirement separately. The requirements
say nothing about what the answer is, so a page that changes overnight cannot invalidate them.
What process cannot see is an agent that visits every page and then copies a number wrong.

*Answer* asks whether the reported values are right, against the answer key and against what the
named site showed the run. What answer cannot see is an agent that guesses right.

The layers are reported separately as well as composed, because "failed" is not a useful thing to
learn about a run that did everything right and mistyped one digit.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from . import lh_answer, lh_evidence
from .protocol import JudgeInput
from .scoring import score_artifact, score_rubric, substance_of

PROCESS_KEY = "rubric_coverage"
ANSWER_KEY = "gold_match"


def _refused_request(error: Exception) -> bool:
    """A 4xx that asking again will not change: the request itself was refused."""

    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in {408, 409, 429}


def _read_count(reply: str, declared: int) -> tuple[int, list[dict[str, Any]], str]:
    """A breadth reply's count, its per-item tally and its reason.

    The tally wins over the stated total when both are there: the total is the
    number a model is most likely to have written from an impression of the run.
    Raises on a reply that states neither.
    """

    start = reply.find("{")
    payload: Any = None
    if start >= 0:
        try:
            payload, _ = json.JSONDecoder().raw_decode(reply[start:])
        except ValueError:
            payload = None
    if isinstance(payload, dict) and ("per_item" in payload or "verified" in payload):
        items = [item for item in payload.get("per_item") or [] if isinstance(item, dict)]
        verified = (
            sum(1 for item in items if item.get("own_page") is True)
            if items
            else int(payload["verified"])
        )
        return min(verified, declared), items, str(payload.get("reason") or "")
    match = re.search(r'"verified"\s*:\s*(\d+)', reply)
    if not match:
        raise ValueError("breadth reply states no count")
    flags = re.findall(r'"own_page"\s*:\s*(true|false)', reply)
    verified = flags.count("true") if flags else int(match.group(1))
    return min(verified, declared), [], ""


class LayeredWebJudge:
    """Judge one canonical Case and Attempt on all three layers."""

    def __init__(
        self,
        *,
        panel_models: tuple[str, ...] | None = None,
        evidence: str = "v3",
        attach_deliverables: bool = True,
        tries: int = 3,
        timeout_seconds: float = 900.0,
        answer: str = "key",
        process_from: str | None = None,
        source_rule: str = "own_page",
        breadth_cap: bool = False,
        prompts: str = "v8r",
        reasoning_effort: str | None = None,
    ) -> None:
        """A single model rules on each requirement separately. ``panel_models`` names several
        instead, and a requirement is then met when most of those that answered say so.

        ``evidence`` and ``answer`` name the way this judge grades. ``"v3"`` is every step of
        the run and the files it delivered, fitted to the evidence budget (``lh_evidence``).
        ``"key"`` grades the values the run delivered against ``answer_key`` (``lh_answer``)
        without visiting any page.

        ``attach_deliverables`` shows the judge the delivered files as well as the steps.
        ``tries`` and ``timeout_seconds`` apply to each judge call.

        ``process_from`` names an earlier verdict file whose process layer is taken for the same
        rollouts instead of asking the judge again -- for a change to the other layers, such as
        a new version of the answer key. A rollout the file lacks, or whose process layer did
        not reach a verdict there, is judged afresh.

        ``source_rule`` says where a value may have been read. ``"own_page"`` keeps the
        rubric's wording: each thing on its own page. ``"named_site"`` accepts any page or data
        of the site the task names, listings included (``lh_evidence``).

        ``breadth_cap`` makes the breadth fraction a cap on the other requirements when
        substance is composed. ``False``, the published setting, scores substance on the
        requirements' own verdicts, so breadth is reported but decides neither delivery nor
        success.

        ``prompts`` picks the wording the judge model is given. ``"v8r"`` is the published one;
        ``lh_evidence.PROMPT_VERSIONS`` lists the earlier ones.

        ``reasoning_effort`` is sent with every judge call when set, as the endpoint's
        ``reasoning_effort`` field. ``None`` sends nothing, which leaves the model at its own
        default.
        """

        if evidence != "v3":
            raise ValueError(f"this judge grades with evidence 'v3' only, not {evidence!r}")
        if answer != "key":
            raise ValueError(f"this judge grades against the answer key only, not {answer!r}")
        self.answer = answer
        if source_rule not in lh_evidence.SOURCE_RULES:
            raise ValueError(f"source_rule must be one of {lh_evidence.SOURCE_RULES}, not {source_rule!r}")
        self.source_rule = source_rule
        self.breadth_cap = bool(breadth_cap)
        if prompts not in lh_evidence.PROMPT_VERSIONS:
            raise ValueError(f"prompts must be one of {lh_evidence.PROMPT_VERSIONS}, not {prompts!r}")
        self.prompts = prompts
        self.reasoning_effort = reasoning_effort or None
        self.panel_models = panel_models
        self.evidence = evidence
        self.attach_deliverables = attach_deliverables
        self.tries = max(1, int(tries))
        self.timeout_seconds = float(timeout_seconds)
        self.process_from = process_from
        self._earlier_process: dict[str, dict[str, Any]] = {}
        if process_from:
            with open(process_from, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    verdict = json.loads(line)
                    layer = ((verdict.get("details") or {}).get("layered_audit") or {}).get("process")
                    if isinstance(layer, dict) and layer.get("status") == "ok" and verdict.get("rollout_id"):
                        self._earlier_process[str(verdict["rollout_id"])] = layer

    def _client(self, models: list[str]) -> Any:
        from .client import HttpReviewClient

        options = {model: {"reasoning_effort": self.reasoning_effort} for model in models} if self.reasoning_effort else None
        return HttpReviewClient(timeout_seconds=self.timeout_seconds, per_model_options=options)

    @property
    def judges_ungated_attempts(self) -> bool:
        """Whether the engine should hand over attempts the evidence gate refused."""

        return True

    async def evaluate(self, judge_input: JudgeInput) -> dict[str, Any]:
        return await asyncio.to_thread(self._evaluate, judge_input)

    def _evaluate(self, judge_input: JudgeInput) -> dict[str, Any]:
        case = dict(judge_input.case)
        attempt = dict(judge_input.attempt)
        task = case["task"]
        judge_data = case.get("judge_data") or {}
        if str(attempt["task_id"]) != str(task["task_id"]):
            raise ValueError("Case and Attempt task_id do not match")
        missing = list(judge_input.missing_evidence)
        coverage = (attempt.get("evidence") or {}).get("coverage") or {}
        partial = bool(missing) and all(
            (coverage.get(key) or {}).get("status") == "partial" for key in missing
        )
        if missing and not partial:
            return self._ungated(task, judge_data, attempt, judge_input)

        artifact = self._artifact_layer(judge_data, judge_input)
        answer = self._answer_key_layer(task, judge_data, attempt, judge_input, artifact)
        process = self._process_layer(task, judge_data, attempt, judge_input)
        composed = self._compose(attempt, artifact, process, answer, judge_input)
        if partial:
            composed["details"]["partial_evidence"] = missing
        return composed

    def _artifact_layer(
        self, judge_data: dict[str, Any], judge_input: JudgeInput
    ) -> dict[str, Any]:
        from .artifacts import (
            file_artifact_coverage,
            load_artifact_manifest,
            write_artifact_manifest,
        )
        import tempfile

        expected = judge_data.get("expected_artifacts") or []
        if not expected:
            return {"required": False, "passed": None}

        task_id = str(judge_input.attempt["task_id"])
        with tempfile.TemporaryDirectory(prefix="layered-judge-") as directory:
            run_dir = Path(directory)
            write_artifact_manifest(run_dir, dict(judge_input.attempt), judge_input)
            coverage = file_artifact_coverage(
                expected,
                None,
                None,
                None,
                manifest=load_artifact_manifest(run_dir, task_id),
                artifact_binding=judge_data.get("artifact_binding"),
                gold_values=self._gold_values(judge_data),
            )
        graded = score_artifact(coverage)
        graded["binding_match"] = coverage.get("artifact_binding_match")
        graded["binding_unresolved_fields"] = coverage.get(
            "artifact_binding_unresolved_fields"
        )
        return graded

    def _process_layer(
        self,
        task: dict[str, Any],
        judge_data: dict[str, Any],
        attempt: dict[str, Any],
        judge_input: JudgeInput | None = None,
    ) -> dict[str, Any]:
        earlier = self._earlier_process.get(str(attempt.get("rollout_id") or ""))
        if earlier is not None:
            return {**earlier, "reused_from": self.process_from}
        return self._process_layer_v3(task, judge_data, attempt, judge_input)

    def _ask(self, client: Any, model: str, content: Any) -> str:
        """The client retries rate limits itself; what it does not retry is a
        timeout or a 5xx, and on a prompt of a quarter of a million tokens
        those are the common failure. A reviewer lost to either reads as no
        quorum, which the aggregate reports as an unjudged attempt.
        """

        from .client import QuotaRefused

        last: Exception | None = None
        for attempt in range(self.tries):
            try:
                return client.ask(model, content) or ""
            except QuotaRefused:
                raise
            except Exception as error:  # noqa: BLE001 - retried, then recorded
                if _refused_request(error):
                    raise
                last = error
                if attempt + 1 < self.tries:
                    time.sleep(10.0 * (attempt + 1))
        assert last is not None
        raise last

    def _process_layer_v3(
        self,
        task: dict[str, Any],
        judge_data: dict[str, Any],
        attempt: dict[str, Any],
        judge_input: JudgeInput | None,
    ) -> dict[str, Any]:
        rubric = list(judge_data.get("rubric") or [])
        if not rubric:
            return {"status": "no_rubric", "coverage": None}

        from .client import evidence_budget
        from .review import (
            RubricModelVerdict,
            RubricReview,
            _parse as parse_review,
        )
        from .scoring import BREADTH, classify

        models = list(self.panel_models or [os.environ["JUDGE_MODEL_NAME"]])
        if not models:
            return {"status": "no_panel", "coverage": None, "detail": "no judge model"}
        client = self._client(models)

        ranges_over = list(judge_data.get("ranges_over") or [])
        evidence = lh_evidence.build_evidence(
            attempt,
            goal=str(task.get("goal") or ""),
            reported=judge_data.get("reported_fields"),
            artifacts=(
                (judge_input.artifacts if judge_input else ())
                if self.attach_deliverables
                else None
            ),
            output_root=judge_input.output_root if judge_input else None,
            budget=evidence_budget(),
            max_images=int(os.getenv("JUDGE_IMAGE_MAX_IMAGES", "8")),
            max_image_bytes=int(os.getenv("JUDGE_IMAGE_MAX_BYTES", str(2_500_000))),
        )
        prompt = lh_evidence.review_prompt(
            rubric, ranges_over, evidence.text, source_rule=self.source_rule, prompts=self.prompts
        )
        content: Any = (
            [{"type": "text", "text": prompt}, *evidence.images] if evidence.images else prompt
        )
        images_refused: list[str] = []

        def ask_review(model: str) -> str:
            nonlocal content
            try:
                return self._ask(client, model, content)
            except Exception as error:  # noqa: BLE001
                if not evidence.images or images_refused or not _refused_request(error):
                    raise
                images_refused.append(f"{type(error).__name__}: {error}"[:300])
                content = prompt
                return self._ask(client, model, content)

        verdicts = []
        for model in models:
            try:
                rulings = None
                error: Exception | None = None
                for _ in range(self.tries):
                    try:
                        rulings = parse_review(ask_review(model), len(rubric))
                        break
                    except ValueError as parse_error:
                        error = parse_error
                if rulings is None:
                    raise error or ValueError("no rulings")
                verdicts.append(RubricModelVerdict(model=model, rubrics=rulings))
            except Exception as failure:  # noqa: BLE001 - recorded, not raised
                verdicts.append(
                    RubricModelVerdict(model=model, error=f"{type(failure).__name__}: {failure}")
                )
        review = RubricReview(
            episode_id=str(attempt.get("rollout_id") or attempt["task_id"]),
            task_id=str(attempt.get("task_id") or ""),
            rubrics=tuple(rubric),
            evidence_sha256=evidence.sha256,
            verdicts=tuple(verdicts),
        )
        record = {
            "judges": list(models),
            "evidence": {**evidence.stats, "images_refused_by_endpoint": images_refused},
            "judge_config": {
                "evidence": self.evidence,
                "max_tokens": client.max_tokens,
                "timeout_seconds": self.timeout_seconds,
                "tries": self.tries,
                "deliverables_attached": self.attach_deliverables,
                "source_rule": self.source_rule,
                "prompts": self.prompts,
                "reasoning_effort": self.reasoning_effort,
            },
            "reviews": [verdict.model_dump() for verdict in review.verdicts],
        }
        if not review.has_quorum:
            return {"status": "no_quorum", "coverage": None, **record}

        counts: dict[int, int] = {}
        count_records: list[dict[str, Any]] = []
        for index, clause in enumerate(rubric):
            kind, declared = classify(clause)
            if kind != BREADTH or not declared or not ranges_over:
                continue
            asked = lh_evidence.count_prompt(
                clause, declared, ranges_over, evidence.text, source_rule=self.source_rule
            )
            votes: list[int] = []
            for model in models:
                entry: dict[str, Any] = {"index": index, "model": model, "declared": declared}
                for _ in range(self.tries):
                    try:
                        verified, per_item, reason = _read_count(
                            self._ask(client, model, asked), declared
                        )
                    except Exception as failure:  # noqa: BLE001 - recorded, not raised
                        entry["error"] = f"{type(failure).__name__}: {failure}"
                        continue
                    entry.update(verified=verified, per_item=per_item, reason=reason)
                    entry.pop("error", None)
                    votes.append(verified)
                    break
                count_records.append(entry)
            if votes:
                counts[index] = int(median(votes))

        unmet = set(review.unmet)
        scored = score_rubric(
            rubric,
            [clause not in unmet for clause in rubric],
            ranges_over=ranges_over,
            observations=attempt.get("observations") or (),
            messages=attempt.get("messages") or (),
            verified_counts=counts,
            weights=judge_data.get("rubric_weights"),
        )
        return {
            "status": "ok",
            "coverage": scored.score,
            "flat_coverage": scored.flat_coverage,
            "perfect": scored.perfect,
            "unmet": list(review.unmet),
            "clauses": [clause.as_dict() for clause in scored.clauses],
            "reviewers_lost": list(review.reviewers_lost),
            "split_by_a_short_panel": list(review.split_by_a_short_panel),
            "breadth_counts": count_records,
            **record,
        }

    def _ungated(
        self,
        task: dict[str, Any],
        judge_data: dict[str, Any],
        attempt: dict[str, Any],
        judge_input: JudgeInput,
    ) -> dict[str, Any]:
        """An attempt the evidence gate refused: a failure if the model caused it."""

        from .scoring import BREADTH, classify

        missing = list(judge_input.missing_evidence)
        cause = lh_evidence.model_failure(attempt.get("outcome") or {})
        if cause is None:
            return {
                "outcome": "not_judged",
                "final_success": None,
                "reason": f"missing required evidence: {', '.join(missing)}",
                "scores": {},
                "evidence_refs": [],
                "details": {"missing_evidence": missing},
            }
        rubric = list(judge_data.get("rubric") or [])
        scored = score_rubric(
            rubric,
            [False] * len(rubric),
            ranges_over=judge_data.get("ranges_over") or (),
            observations=attempt.get("observations") or (),
            messages=attempt.get("messages") or (),
            verified_counts={
                index: 0 for index, clause in enumerate(rubric) if classify(clause)[0] == BREADTH
            },
            weights=judge_data.get("rubric_weights"),
        )
        process = {
            "status": "ok",
            "coverage": scored.score,
            "flat_coverage": scored.flat_coverage,
            "perfect": False,
            "judges": [],
            "unmet": rubric,
            "clauses": [clause.as_dict() for clause in scored.clauses],
            "reviewers_lost": [],
            "split_by_a_short_panel": [],
            "ruled_without_review": {"missing_evidence": missing, "model_failure": cause},
        }
        artifact = self._artifact_layer(judge_data, judge_input)
        key = lh_answer.load_answer_key(judge_data)
        answer = (
            lh_answer.grade_nothing(key, reason="model_failed_before_evidence")
            if key is not None
            else {"status": "no_key", "scheme": lh_answer.ANSWER_KEY_SCHEME, "match": None}
        )
        composed = self._compose(attempt, artifact, process, answer, judge_input)
        composed.update(
            outcome="failure", final_success=False, reason="model_failed_before_evidence"
        )
        return composed

    def _answer_key_layer(
        self,
        task: dict[str, Any],
        judge_data: dict[str, Any],
        attempt: dict[str, Any],
        judge_input: JudgeInput,
        artifact: dict[str, Any],
    ) -> dict[str, Any]:
        key = lh_answer.load_answer_key(judge_data)
        if key is None:
            return {"status": "no_key", "scheme": lh_answer.ANSWER_KEY_SCHEME, "match": None}

        from .client import evidence_budget

        model = list(self.panel_models or [os.environ["JUDGE_MODEL_NAME"]])[0]
        client = self._client([model])
        result = lh_answer.grade_answers(
            key=key,
            goal=str(task.get("goal") or ""),
            attempt=attempt,
            artifacts=list(judge_input.artifacts or ()),
            output_root=judge_input.output_root,
            expected_artifacts=list(judge_data.get("expected_artifacts") or []),
            artifact_passed=artifact.get("passed"),
            ask=lambda content: self._ask(client, model, content),
            budget=evidence_budget(),
            max_image_bytes=int(os.getenv("JUDGE_IMAGE_MAX_BYTES", str(2_500_000))),
            prompts=self.prompts,
        )
        result["answer_config"] = {
            "answer": self.answer, "model": model, "gold_version": key.gold_version,
            "prompts": self.prompts, "reasoning_effort": self.reasoning_effort,
        }
        return result

    def _compose(
        self,
        attempt: dict[str, Any],
        artifact: dict[str, Any],
        process: dict[str, Any],
        answer: dict[str, Any],
        judge_input: JudgeInput,
    ) -> dict[str, Any]:
        if (
            self.answer == "key"
            and answer.get("scheme") == lh_answer.ANSWER_KEY_SCHEME
            and answer.get("status") != "no_key"
        ):
            return self._compose_key(artifact, process, answer, judge_input)
        scores: dict[str, Any] = {}
        if process.get("coverage") is not None:
            scores[PROCESS_KEY] = process["coverage"]
        if answer.get("match") is not None:
            scores[ANSWER_KEY] = answer["match"]

        blocked = [
            f"{name}:{layer.get('status')}"
            for name, layer in (("process", process), ("answer", answer))
            if layer.get("status") in {"no_panel", "no_quorum"}
        ]
        artifact_failed = artifact.get("passed") is False
        process_clean = process.get("coverage") == 1.0
        answer_clean = answer.get("match") in (1.0, None)

        if artifact_failed:
            outcome, reason = "failure", "declared_artifact_missing"
        elif blocked:
            outcome, reason = "not_judged", f"layer_unavailable:{','.join(blocked)}"
        elif process_clean and answer_clean:
            outcome, reason = "success", "all_layers_clean"
        elif answer.get("match") == 0.0 and process_clean:
            outcome, reason = "partial", "process_clean_but_answer_wrong"
        elif process.get("coverage") not in (None, 0.0):
            outcome, reason = "partial", "incomplete_process_coverage"
        else:
            outcome, reason = "failure", "process_requirements_unmet"

        audit: dict[str, Any] = {
            "artifact": artifact,
            "process": process,
            "answer": answer,
        }
        stale = answer.get("stale_sources") or []
        if stale:
            audit["benchmark_health"] = {"snapshot_stale_sources": stale}
        if not self.breadth_cap:
            audit["composition"] = {
                "substance": substance_of(process.get("clauses") or [], cap=False),
                "delivery": None,
                "breadth_cap": False,
            }
        return {
            "outcome": outcome,
            "final_success": outcome == "success",
            "reason": reason,
            "scores": scores,
            "evidence_refs": list(judge_input.attempt.get("artifact_refs") or []),
            "details": {"layered_audit": audit},
        }

    def _compose_key(
        self,
        artifact: dict[str, Any],
        process: dict[str, Any],
        answer: dict[str, Any],
        judge_input: JudgeInput,
    ) -> dict[str, Any]:
        """Success is every substantive requirement met and every value right.

        Breadth -- how many of the things were read where the rubric says --
        stays in the process layer's report but no longer decides success: a
        value that is right and came from the named site already shows the
        thing was read, and the substantive requirements still say how.
        """

        scores: dict[str, Any] = {}
        if process.get("coverage") is not None:
            scores[PROCESS_KEY] = process["coverage"]
        if answer.get("match") is not None:
            scores[ANSWER_KEY] = answer["match"]
        blocked = [
            f"{name}:{layer.get('status')}"
            for name, layer in (("process", process), ("answer", answer))
            if layer.get("status") in {"no_panel", "no_quorum"}
        ]
        substance = substance_of(process.get("clauses") or [], cap=self.breadth_cap)
        composition: dict[str, Any] = {"substance": substance, "delivery": None, "breadth_cap": self.breadth_cap}
        if artifact.get("passed") is False:
            outcome, reason = "failure", "declared_artifact_missing"
        elif blocked:
            outcome, reason = "not_judged", f"layer_unavailable:{','.join(blocked)}"
        else:
            done = 1.0 if substance is None else substance
            match = float(answer.get("match") or 0.0)
            delivery = done * match
            composition["delivery"] = delivery

            def full(value: float) -> bool:
                return value >= 1.0 - 1e-9

            if full(done) and full(match):
                outcome, reason = "success", "all_layers_clean"
            elif delivery <= 0.0:
                outcome, reason = "failure", ("answer_all_wrong" if done > 0 else "process_requirements_unmet")
            elif full(done):
                outcome, reason = "partial", "process_clean_but_answer_wrong"
            elif full(match):
                outcome, reason = "partial", "answer_right_but_process_incomplete"
            else:
                outcome, reason = "partial", "process_and_answer_incomplete"
        return {
            "outcome": outcome,
            "final_success": outcome == "success",
            "reason": reason,
            "scores": scores,
            "evidence_refs": list(judge_input.attempt.get("artifact_refs") or []),
            "details": {
                "layered_audit": {
                    "artifact": artifact,
                    "process": process,
                    "answer": answer,
                    "composition": composition,
                }
            },
        }

    @staticmethod
    def _gold_values(judge_data: dict[str, Any]) -> dict[str, Any]:
        gold = judge_data.get("gold_schema") or {}
        return {
            str(field.get("field_id") or field.get("field")): field.get("expected")
            for field in gold.get("fields") or []
            if field.get("field_id") or field.get("field")
        }
