"""Benchmark scores as the paper reports them: every task in the denominator.

``aggregate.py`` averages over the attempts that were graded, which is the right account of a
judging pass. A benchmark score is a statement about all the tasks, so here each task counts
once, and a task with no graded attempt -- not attempted, or not judged -- counts as zero.

* ``strict_success``: tasks whose attempt succeeded, over all tasks.
* ``delivery``: per task, the share of substantive requirements met times the share of key values
  right; for a task with no answer key, times the share of things read on their own page instead.
  Averaged over all tasks.
* ``answer_match``: the share of key values right, averaged over the tasks that have a key.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .benchmark import BenchmarkBundle


def _layer(verdict: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    layer = ((verdict.get("details") or {}).get("layered_audit") or {}).get(name)
    return layer if isinstance(layer, Mapping) else {}


def _graded(verdict: Mapping[str, Any] | None) -> bool:
    return verdict is not None and verdict.get("judge_status") == "completed" and verdict.get("outcome") != "not_judged"


def scores_over_all_tasks(bundle: BenchmarkBundle, verdicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Strict success, delivery and answer match over every task of the benchmark.

    Needs at most one verdict per task: with several attempts at a task there is no one score
    for it, and which attempt to count is the caller's decision, not this function's.
    """

    per_task = Counter(str(verdict.get("task_id")) for verdict in verdicts)
    repeated = sorted(task_id for task_id, count in per_task.items() if count > 1)
    if repeated:
        return {
            "available": False,
            "reason": f"{len(repeated)} tasks have more than one verdict (first: {repeated[:3]}); "
            "aggregate one attempt per task",
        }
    by_task = {str(verdict.get("task_id")): verdict for verdict in verdicts}
    tasks = [str(case["task"]["task_id"]) for case in bundle.cases]
    keyed = [
        str(case["task"]["task_id"]) for case in bundle.cases
        if ((case.get("judge_data") or {}).get("answer_key") or {}).get("fields")
    ]
    strict = delivery = answer = 0.0
    graded = 0
    for task_id in tasks:
        verdict = by_task.get(task_id)
        if not _graded(verdict):
            continue
        graded += 1
        strict += bool(verdict.get("final_success"))
        answer_layer = _layer(verdict, "answer")
        substance = _layer(verdict, "composition").get("substance")
        breadth = [clause for clause in _layer(verdict, "process").get("clauses") or [] if clause.get("kind") == "breadth"]
        expected = sum(int(clause.get("expected") or 0) for clause in breadth)
        observed = sum(
            int(clause["observed"]) if clause.get("observed") is not None
            else round(float(clause.get("raw") or 0) * int(clause.get("expected") or 0))
            for clause in breadth
        )
        coverage = observed / expected if expected else 1.0
        has_key = (
            answer_layer.get("scheme") is not None and answer_layer.get("match") is not None
            and answer_layer.get("status") != "no_key"
        )
        done = substance if substance is not None else 1.0
        if not (substance is None and not has_key):
            delivery += done * (float(answer_layer["match"]) if has_key else coverage)
        if task_id in keyed:
            answer += float((verdict.get("scores") or {}).get("gold_match") or 0.0)
    return {
        "available": True,
        "tasks": len(tasks),
        "tasks_with_a_graded_attempt": graded,
        "tasks_with_an_answer_key": len(keyed),
        "strict_success": round(strict / len(tasks), 6),
        "delivery": round(delivery / len(tasks), 6),
        "answer_match": round(answer / len(keyed), 6) if keyed else None,
    }
