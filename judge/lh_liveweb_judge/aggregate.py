"""Reduce the verdicts of one judging pass to scores.

The headline is the strict success rate, and the finer scores are reported beside it rather
than folded into it. Two denominators are kept apart: attempts the benchmark could grade,
which is what the rate is over, and attempts it could not, which are reported separately and
never counted as failures.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .benchmark import BenchmarkBundle
from .lh_answer import ANSWER_KEY_SCHEME
from .scoring import substance_of

BANDS = ("easy", "medium", "hard")


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _layer(row: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    audit = (row.get("details") or {}).get("layered_audit") or {}
    layer = audit.get(name)
    return layer if isinstance(layer, Mapping) else {}


def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    judged = [row for row in rows if row.get("judge_status") == "completed"]
    gradable = [row for row in judged if row.get("outcome") != "not_judged"]
    summary: dict[str, Any] = {
        "verdicts": len(rows),
        "gradable_attempts": len(gradable),
        "ungradable_attempts": len(judged) - len(gradable),
        "successes": sum(bool(row.get("final_success")) for row in gradable),
        "success_rate": None,
        "outcomes": dict(Counter(str(row.get("outcome")) for row in gradable)),
    }
    if not gradable:
        return summary
    summary["success_rate"] = round(summary["successes"] / len(gradable), 6)

    scores = [row.get("scores") or {} for row in gradable]
    summary["mean_process_score"] = _mean(
        [s["rubric_coverage"] for s in scores if s.get("rubric_coverage") is not None]
    )
    summary["mean_answer_match"] = _mean(
        [s["gold_match"] for s in scores if s.get("gold_match") is not None]
    )
    summary["mean_artifact_score"] = _mean(
        [
            _layer(row, "artifact")["score"]
            for row in gradable
            if _layer(row, "artifact").get("score") is not None
        ]
    )
    summary["mean_flat_coverage"] = _mean(
        [
            _layer(row, "process")["flat_coverage"]
            for row in gradable
            if _layer(row, "process").get("flat_coverage") is not None
        ]
    )

    delivery = []
    substance_all = []
    breadth_all = []
    for row in gradable:
        clauses = _layer(row, "process").get("clauses") or []
        composition = _layer(row, "composition")
        substance = composition["substance"] if "substance" in composition else substance_of(clauses)
        answer = _layer(row, "answer")
        keyed = answer.get("scheme") == ANSWER_KEY_SCHEME and answer.get("match") is not None
        if substance is None and not keyed:
            continue
        breadth = [c for c in clauses if c.get("kind") == "breadth"]
        expected = sum(int(c.get("expected") or 0) for c in breadth)
        observed = sum(_observed(c) for c in breadth)
        coverage = observed / expected if expected else 1.0
        if substance is not None:
            substance_all.append(substance)
            breadth_all.append(coverage)
        done = substance if substance is not None else 1.0
        delivery.append(done * (float(answer["match"]) if keyed else coverage))
    summary["mean_substance_score"] = _mean(substance_all)
    summary["mean_breadth_score"] = _mean(breadth_all)
    summary["mean_delivery_score"] = _mean(delivery)

    summary["failure_attribution"] = dict(
        Counter(
            str(row.get("reason"))
            for row in gradable
            if not row.get("final_success")
        )
    )
    summary.update(_recall_gap(gradable))
    return summary


def _recall_gap(gradable: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How much of the benchmark a model answers without doing the work.

    Two rates over the same attempts:

    ``answer_correct_rate``
        Delivered the right values and the required file. This is what a user
        would call success -- they see a correct answer and do not see how it
        was reached.

    ``success_rate_on_answer_checkable``
        The same attempts, also required to satisfy the process requirements.

    The difference is the interesting part. These tasks range over public
    reference data, so a model can answer many of them from memory without
    opening anything, and from the output the two are indistinguishable. The
    gap is the only available estimate of how often that happened.

    Restricted to attempts where the answer layer actually checked something.
    Counting a task with no gold as answer-correct would inflate the rate for
    free and make the gap noise, and the two rates must share a denominator or
    subtracting them means nothing.
    """

    checkable = [
        row
        for row in gradable
        if (row.get("scores") or {}).get("gold_match") is not None
    ]
    if not checkable:
        return {
            "answer_checkable_attempts": 0,
            "answer_correct_rate": None,
            "success_rate_on_answer_checkable": None,
            "recall_gap": None,
        }
    answered = sum(
        1
        for row in checkable
        if (row.get("scores") or {}).get("gold_match") == 1.0
        and _layer(row, "artifact").get("passed") is not False
    )
    succeeded = sum(1 for row in checkable if row.get("final_success"))
    answer_rate = answered / len(checkable)
    success_rate = succeeded / len(checkable)
    return {
        "answer_checkable_attempts": len(checkable),
        "answer_correct_rate": round(answer_rate, 6),
        "success_rate_on_answer_checkable": round(success_rate, 6),
        "recall_gap": round(answer_rate - success_rate, 6),
    }


def aggregate_verdicts(
    bundle: BenchmarkBundle, verdicts: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Aggregate canonical long-horizon Verdicts without invoking a Judge."""

    definition = bundle.definition
    seen: set[tuple[str, str]] = set()
    judge_run_ids: set[str] = set()
    prepared: list[dict[str, Any]] = []
    for item in verdicts:
        row = dict(item)
        if row.get("benchmark_id") != definition["benchmark_id"]:
            raise ValueError("Verdict benchmark_id does not match Benchmark")
        if row.get("benchmark_version") != definition["version"]:
            raise ValueError("Verdict benchmark_version does not match Benchmark")
        task_id = str(row.get("task_id") or "")
        if task_id not in bundle.cases_by_task_id:
            raise ValueError(f"Verdict task_id is not in Benchmark: {task_id!r}")
        key = (task_id, str(row.get("rollout_id") or ""))
        if key in seen:
            raise ValueError(f"Duplicate task_id/rollout_id Verdict: {key!r}")
        seen.add(key)
        judge_run_ids.add(str(row.get("judge_run_id") or ""))
        case = bundle.cases_by_task_id[task_id]
        metrics = (case.get("judge_data") or {}).get("difficulty_metrics") or {}
        row["_band"] = str(metrics.get("band") or "unmeasured")
        prepared.append(row)

    if len(judge_run_ids) > 1:
        raise ValueError("Cannot aggregate Verdicts from multiple judge_run_id values")

    graded_task_ids = {
        str(row.get("task_id"))
        for row in prepared
        if row.get("judge_status") == "completed"
        and row.get("outcome") != "not_judged"
    }
    summary: dict[str, Any] = {
        "schema_version": "long-horizon-summary/v1",
        "benchmark_id": definition["benchmark_id"],
        "benchmark_version": definition["version"],
        "judge_run_id": next(iter(judge_run_ids), None),
        "total_cases": len(bundle.cases),
        "cases_attempted": len({str(row.get("task_id")) for row in prepared}),
        "cases_graded": len(graded_task_ids),
        **_summarize(prepared),
    }
    summary["by_band"] = {
        band: _summarize([row for row in prepared if row["_band"] == band])
        for band in BANDS
    }
    summary["benchmark_health"] = _health(prepared)
    summary["judge"] = _judge_settings(prepared)
    return summary


def _judge_settings(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def shared(values: Iterable[Any]) -> Any:
        found: list[Any] = []
        for value in values:
            if value not in (None, "", {}) and value not in found:
                found.append(value)
        return found[0] if len(found) == 1 else (found or None)

    answers = [_layer(row, "answer") for row in rows]
    return {
        "process": shared(_layer(row, "process").get("judge_config") for row in rows),
        "process_judges": shared(_layer(row, "process").get("judges") for row in rows),
        "process_reused_from": shared(_layer(row, "process").get("reused_from") for row in rows),
        "answer": shared(
            {name: value for name, value in (answer.get("answer_config") or {}).items() if name != "gold_version"}
            for answer in answers
        ),
        "gold_version": shared(answer.get("gold_version") for answer in answers),
    }


def _observed(clause: Mapping[str, Any]) -> int:
    """Named things verified for a breadth clause.

    When the count call failed the clause was scored on the panel's binary
    verdict, and breadth has to follow it: read as zero, the same task would
    count full marks in its process score and none in its breadth.
    """

    if clause.get("observed") is not None:
        return int(clause["observed"])
    return round(float(clause.get("raw") or 0) * int(clause.get("expected") or 0))


def _health(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What was wrong with the benchmark while this score was produced."""

    stale: Counter[str] = Counter()
    for row in rows:
        health = _layer(row, "benchmark_health")
        for field in health.get("snapshot_stale_sources") or []:
            stale[f"{row.get('task_id')}:{field}"] += 1

    gradable = [
        row
        for row in rows
        if row.get("judge_status") == "completed" and row.get("outcome") != "not_judged"
    ]
    without_gold = sorted(
        {
            str(row.get("task_id"))
            for row in gradable
            if (row.get("scores") or {}).get("gold_match") is None
        }
    )
    panels_unavailable = sum(
        1 for row in rows if str(row.get("reason") or "").startswith("layer_unavailable")
    )
    short_panels = sum(
        1 for row in rows if (_layer(row, "process").get("split_by_a_short_panel") or [])
    )
    breadth_on_binary = sum(
        1
        for row in gradable
        if any(
            clause.get("kind") == "breadth" and clause.get("observed") is None
            for clause in _layer(row, "process").get("clauses") or []
        )
    )
    health = {
        "cases_with_stale_gold": len({key.split(":", 1)[0] for key in stale}),
        "stale_gold_fields": sorted(stale),
        "attempts_with_no_panel": panels_unavailable,
        "attempts_decided_by_a_short_panel": short_panels,
        "attempts_with_breadth_on_binary_verdict": breadth_on_binary,
        "cases_without_gold": len(without_gold),
        "gold_coverage": (
            round(1 - len(without_gold) / len(gradable), 6) if gradable else None
        ),
        "cases_missing_gold": without_gold,
    }
    keyed = [row for row in gradable if _layer(row, "answer").get("scheme") == ANSWER_KEY_SCHEME]
    if keyed:
        health["answer_key"] = _answer_key_health(keyed)
    return health


def _answer_key_health(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How far the answer key has aged, and how much of the grading rested on the run's own evidence."""

    stats = [(_layer(row, "answer").get("stats") or {}) for row in rows]
    stable = sum(int(item.get("stable_with_evidence") or 0) for item in stats)
    drifted = sum(int(item.get("stable_drift") or 0) for item in stats)
    if all("evidence_needed" in item for item in stats if item):
        reported = sum(int(item.get("evidence_needed") or 0) for item in stats)
        backed = sum(int(item.get("evidence_found") or 0) for item in stats)
    else:
        reported = sum(int(item.get("reported") or 0) for item in stats)
        backed = sum(int(item.get("reported_with_evidence") or 0) for item in stats)
    return {
        "attempts": len(rows),
        "answer_unavailable": sum(1 for row in rows if _layer(row, "answer").get("status") == "no_key"),
        "stable_drift_fields": sorted(
            {
                f"{row.get('task_id')}:{field}"
                for row in rows
                for field in (_layer(row, "answer").get("stats") or {}).get("stable_drift_fields") or []
            }
        ),
        "stable_drift_rate": round(drifted / stable, 6) if stable else None,
        "trace_evidence_rate": round(backed / reported, 6) if reported else None,
    }
