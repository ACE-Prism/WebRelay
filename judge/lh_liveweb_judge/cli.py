"""Command line: from a harness's step log to benchmark scores.

    python -m lh_liveweb_judge convert   --benchmark LH-LiveWeb --steps run/steps.jsonl
    python -m lh_liveweb_judge check     --benchmark LH-LiveWeb --attempts run/attempts.jsonl
    python -m lh_liveweb_judge judge     --benchmark LH-LiveWeb --attempts run/attempts.jsonl --output run/verdicts.jsonl
    python -m lh_liveweb_judge aggregate --benchmark LH-LiveWeb --verdicts run/verdicts.jsonl --output run/summary.json

``convert`` and ``check`` call no model. ``judge`` saves each verdict as it arrives; run again with
the same ``--output`` it judges only the attempts that still have no ruling. ``validate`` checks
the benchmark folder itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .aggregate import aggregate_verdicts
from .benchmark import BenchmarkBundle, load_benchmark
from .benchmark_scores import scores_over_all_tasks
from .engine import evaluate_attempts
from .layered_web import LayeredWebJudge
from .record import StepLogError, check_record, convert_step_logs
from .validation import validate_schema

REQUIRED_ENVIRONMENT = ("JUDGE_MODEL_NAME", "JUDGE_MODEL_URL", "JUDGE_MODEL_API_KEY")


def _read_jsonl(path: Path, *, tolerate_broken_lines: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                if tolerate_broken_lines:
                    continue
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                if tolerate_broken_lines:
                    continue
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def _count(number: int, one: str, several: str | None = None) -> str:
    return f"{number} {one}" if number == 1 else f"{number} {several or one + 's'}"


def _line(row: Mapping[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(_line(row))
    temporary.replace(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lh_liveweb_judge",
        description="Turn a step log into a record, check it, judge it, and aggregate the verdicts.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="Check the benchmark folder.")
    validate.add_argument("--benchmark", type=Path, required=True, help="The LH-LiveWeb folder.")

    convert = commands.add_parser(
        "convert", help="Turn a harness's step log into the record the judge reads. Calls no model."
    )
    convert.add_argument(
        "--steps",
        type=Path,
        required=True,
        help="steps.jsonl, one attempt per line. File paths in it are relative to its folder, "
        "and attempts.jsonl and artifacts.jsonl are written there.",
    )
    convert.add_argument("--benchmark", type=Path, help="The LH-LiveWeb folder; with it, task ids are checked.")
    convert.add_argument("--run-id", help="A name for this run. Defaults to the name of the step log's folder.")

    check = commands.add_parser(
        "check", help="Say what the judge will be able to do with each recorded attempt. Calls no model."
    )
    check.add_argument("--benchmark", type=Path, required=True, help="The LH-LiveWeb folder.")
    check.add_argument("--attempts", type=Path, required=True)
    check.add_argument("--artifacts", type=Path, help="Defaults to artifacts.jsonl beside the attempts.")
    check.add_argument("--output-root", type=Path, help="Defaults to the attempts' folder.")

    judge = commands.add_parser(
        "judge",
        help="Judge recorded attempts. Run again with the same --output, it judges only those still without a ruling.",
    )
    judge.add_argument("--benchmark", type=Path, required=True, help="The LH-LiveWeb folder.")
    judge.add_argument("--attempts", type=Path, required=True, help="attempts.jsonl, one recorded attempt per line.")
    judge.add_argument(
        "--artifacts",
        type=Path,
        help="artifacts.jsonl, one saved file per line. Defaults to artifacts.jsonl beside the attempts.",
    )
    judge.add_argument(
        "--output-root",
        type=Path,
        help="The folder the paths in the attempts and artifacts are relative to. Defaults to the attempts' folder.",
    )
    judge.add_argument("--output", type=Path, required=True, help="Where to write verdicts.jsonl.")
    judge.add_argument(
        "--rejudge", action="store_true", help="Discard what --output already holds and judge every attempt again."
    )
    judge.add_argument("--judge-run-id", help="A name for this judging pass, recorded in every verdict.")
    judge.add_argument(
        "--judge-config",
        type=Path,
        help=(
            "A judge config to use instead of the benchmark's judge_config.json. Verdicts from "
            "different configs are different measurements; write them to a separate --output."
        ),
    )
    judge.add_argument("--concurrency", type=int, default=1, help="How many attempts to judge at once.")
    judge.add_argument(
        "--max-unavailable",
        type=float,
        default=0.1,
        help=(
            "Fail the command when this share of attempts came back with no ruling from the "
            "judge model. Those verdicts carry no scores, and aggregating them reports a "
            "system as having scored badly when it was not scored at all."
        ),
    )

    aggregate = commands.add_parser("aggregate", help="Aggregate verdicts into benchmark scores.")
    aggregate.add_argument("--benchmark", type=Path, required=True, help="The LH-LiveWeb folder.")
    aggregate.add_argument("--verdicts", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "convert":
            return _convert(args)
        bundle = load_benchmark(args.benchmark)
        if args.command == "validate":
            return _validate(bundle)
        if args.command == "check":
            return _check(args, bundle)
        if args.command == "aggregate":
            return _aggregate(args, bundle)
        return _judge(args, bundle)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _validate(bundle: BenchmarkBundle) -> int:
    keyed = sum(1 for case in bundle.cases if (case.get("judge_data") or {}).get("answer_key"))
    summary = {
        "benchmark_id": bundle.definition["benchmark_id"],
        "version": bundle.definition["version"],
        "cases": len(bundle.cases),
        "cases_with_answer_key": keyed,
        "judge_config": dict(bundle.judge_config or {}),
        "required_evidence": list(bundle.definition["required_evidence"]),
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


def _convert(args: argparse.Namespace) -> int:
    root = args.steps.resolve().parent
    bundle = load_benchmark(args.benchmark) if args.benchmark else None
    try:
        attempts, artifacts = convert_step_logs(
            _read_jsonl(args.steps), root=root, run_id=args.run_id or root.name or "run", bundle=bundle
        )
    except StepLogError as error:
        print(f"error: {args.steps}: {error}", file=sys.stderr)
        return 2
    _write_jsonl(root / "attempts.jsonl", attempts)
    _write_jsonl(root / "artifacts.jsonl", artifacts)
    print(
        f"{_count(len(attempts), 'attempt')} and {_count(len(artifacts), 'file')} written to "
        f"{root / 'attempts.jsonl'} and artifacts.jsonl"
    )
    return 0


def _record(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path]:
    """The attempts, their artifacts, and the folder their paths are relative to."""

    attempts = _read_jsonl(args.attempts)
    artifacts_path = args.artifacts
    if artifacts_path is None:
        candidate = args.attempts.parent / "artifacts.jsonl"
        artifacts_path = candidate if candidate.is_file() else None
    artifacts = _read_jsonl(artifacts_path) if artifacts_path else []
    return attempts, artifacts, args.output_root or args.attempts.parent


def _check(args: argparse.Namespace, bundle: BenchmarkBundle) -> int:
    attempts, artifacts, output_root = _record(args)
    reports = check_record(bundle, attempts, artifacts, output_root=output_root)
    failed = 0
    for report in reports:
        failed += bool(report["errors"])
        state = "CANNOT BE JUDGED" if report["errors"] else ("ok, with warnings" if report["warnings"] else "ok")
        facts = []
        if "tool_calls" in report:
            facts.append(f"{report['tool_calls']} tool calls, {report['tool_calls_with_a_page_url']} with a page URL")
        if "tool_calls_on_the_named_site" in report:
            facts.append(f"{report['tool_calls_on_the_named_site']} on the named site")
        if report.get("files_delivered") is not None:
            facts.append(f"{len(report['files_delivered'])} files delivered")
        if "artifact_layer_passes" in report:
            facts.append("declared deliverable present" if report["artifact_layer_passes"] else "declared deliverable MISSING")
        print(f"{report['task_id']} ({report['rollout_id']}): {state}" + (" | " + "; ".join(facts) if facts else ""))
        for line in report["errors"]:
            print(f"    error: {line}")
        for line in report["warnings"]:
            print(f"    warning: {line}")
    print(f"{_count(len(reports), 'attempt')} checked, {failed} cannot be judged")
    problem = _svg_rendering_problem()
    if problem:
        print(
            f"warning: this machine cannot render SVG ({problem}). The judge will fail on an attempt that "
            "delivers an .svg file; install the cairo library first."
        )
    return 1 if failed else 0


def _svg_rendering_problem() -> str | None:
    """Why a delivered SVG could not be shown to the judge model here, or None when it can."""

    try:
        import cairosvg

        cairosvg.svg2png(bytestring=b'<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"/>')
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}: {str(error).splitlines()[0][:120] if str(error) else 'no detail'}"
    return None


def _ruled(verdict: Mapping[str, Any]) -> bool:
    """Whether the attempt was graded. An attempt that was not is judged again on the next run."""

    return verdict.get("judge_status") == "completed" and verdict.get("outcome") != "not_judged"


def _judging_of(verdict: Mapping[str, Any]) -> dict[str, Any]:
    """What a verdict says it was judged with. A verdict reached without asking a model names no judge."""

    process = ((verdict.get("details") or {}).get("layered_audit") or {}).get("process") or {}
    said = {"benchmark_version": verdict.get("benchmark_version")}
    if process.get("judges"):
        config = process.get("judge_config") or {}
        said.update(
            judge=list(process["judges"]),
            prompts=config.get("prompts"),
            reasoning_effort=config.get("reasoning_effort"),
            source_rule=config.get("source_rule"),
        )
    return said


def _earlier_verdicts(
    paths: list[Path], attempts: list[dict[str, Any]], judging: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Verdicts already in the output that stand: graded, for these attempts, and judged the same way."""

    task_of = {str(attempt["rollout_id"]): attempt["task_id"] for attempt in attempts}
    kept: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.is_file():
            continue
        for verdict in _read_jsonl(path, tolerate_broken_lines=True):
            rollout_id = str(verdict.get("rollout_id"))
            if task_of.get(rollout_id) != verdict.get("task_id") or not _ruled(verdict):
                kept.pop(rollout_id, None)
                continue
            earlier = _judging_of(verdict)
            differing = sorted(name for name in earlier if earlier[name] != judging[name])
            if differing:
                raise ValueError(
                    f"{path} holds verdicts judged with "
                    + ", ".join(f"{name} {earlier[name]!r}" for name in differing)
                    + "; this pass would judge with "
                    + ", ".join(f"{name} {judging[name]!r}" for name in differing)
                    + ". Write this pass to another --output, or pass --rejudge to judge every attempt again."
                )
            kept[rollout_id] = verdict
    return kept


def _progress(verdict: Mapping[str, Any]) -> str:
    if verdict.get("judge_status") != "completed":
        return f"{verdict.get('judge_status')}: {str(verdict.get('reason'))[:160]}"
    if verdict.get("final_success"):
        return "success"
    return f"{verdict.get('outcome')} ({verdict.get('reason')})"


def _judge(args: argparse.Namespace, bundle: BenchmarkBundle) -> int:
    missing = [name for name in REQUIRED_ENVIRONMENT if not os.environ.get(name)]
    if missing:
        raise ValueError(
            f"set {', '.join(missing)}: the judge model's name, the base URL of its "
            "OpenAI-compatible endpoint, and the key for it"
        )
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    attempts, artifacts, output_root = _record(args)
    for attempt in attempts:
        validate_schema(attempt, "trajectory.schema.json")
        if attempt["task_id"] not in bundle.cases_by_task_id:
            raise ValueError(f"attempt {attempt['rollout_id']!r}: task_id {attempt['task_id']!r} is not in the benchmark")
    for artifact in artifacts:
        validate_schema(artifact, "artifact.schema.json")
    repeated = [rollout_id for rollout_id, count in Counter(str(a["rollout_id"]) for a in attempts).items() if count > 1]
    if repeated:
        raise ValueError(f"rollout_id must be unique; used more than once: {repeated[:3]}")

    judge_config = (
        json.loads(args.judge_config.read_text(encoding="utf-8"))
        if args.judge_config
        else dict(bundle.judge_config or {})
    )
    judge = LayeredWebJudge(**judge_config)
    judging = {
        "benchmark_version": bundle.definition["version"],
        "judge": list(judge.panel_models or [os.environ["JUDGE_MODEL_NAME"]]),
        "prompts": judge.prompts,
        "reasoning_effort": judge.reasoning_effort,
        "source_rule": judge.source_rule,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    unfinished = args.output.with_name(args.output.name + ".partial")
    if args.rejudge:
        args.output.unlink(missing_ok=True)
        unfinished.unlink(missing_ok=True)
    kept = _earlier_verdicts([args.output, unfinished], attempts, judging)
    passes = sorted({str(verdict.get("judge_run_id")) for verdict in kept.values()})
    if len(passes) > 1:
        raise ValueError(
            f"{args.output} holds verdicts of several judging passes ({passes[:3]}); pass --rejudge to judge every attempt again"
        )
    if passes and args.judge_run_id and args.judge_run_id != passes[0]:
        raise ValueError(
            f"--judge-run-id {args.judge_run_id!r} is not the {passes[0]!r} of the verdicts already in {args.output}; "
            "leave the option out to continue that pass, or pass --rejudge to start over"
        )
    judge_run_id = args.judge_run_id or (passes[0] if passes else f"judge-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    pending = [attempt for attempt in attempts if str(attempt["rollout_id"]) not in kept]
    if kept:
        print(
            f"{len(kept)} of {len(attempts)} attempts already have a ruling in {args.output}; judging the other {len(pending)}",
            file=sys.stderr, flush=True,
        )
    with unfinished.open("w", encoding="utf-8") as file:
        for verdict in kept.values():
            file.write(_line(verdict))
    done = len(kept)

    async def judge_all() -> list[dict[str, Any]]:
        gate = asyncio.Semaphore(args.concurrency)

        async def judge_one(attempt: dict[str, Any]) -> dict[str, Any]:
            nonlocal done
            async with gate:
                verdict = (
                    await evaluate_attempts(
                        bundle, [attempt], judge, artifacts=artifacts, output_root=output_root,
                        judge_run_id=judge_run_id, concurrency=args.concurrency,
                    )
                )[0]
            with unfinished.open("a", encoding="utf-8") as file:
                file.write(_line(verdict))
            done += 1
            print(f"judged {done}/{len(attempts)}: {verdict['task_id']} {_progress(verdict)}", file=sys.stderr, flush=True)
            return verdict

        return list(await asyncio.gather(*(judge_one(attempt) for attempt in pending)))

    def interrupted(signum: int, frame: Any) -> None:
        print(
            f"\ninterrupted: the verdicts judged so far are in {unfinished}; run the same command to judge the rest",
            file=sys.stderr, flush=True,
        )
        os._exit(130)

    try:
        previous = signal.signal(signal.SIGINT, interrupted)
    except ValueError:
        previous = None
    try:
        judged = {str(verdict["rollout_id"]): verdict for verdict in asyncio.run(judge_all())}
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    verdicts = [kept.get(str(attempt["rollout_id"])) or judged[str(attempt["rollout_id"])] for attempt in attempts]
    _write_jsonl(args.output, verdicts)
    unfinished.unlink(missing_ok=True)
    return _report_unruled(verdicts, threshold=args.max_unavailable)


def _report_unruled(verdicts: list[dict[str, Any]], *, threshold: float) -> int:
    """A judge that cannot reach its model still writes a verdict per attempt, with no scores. A script
    that went on to aggregate would report a system that was never scored as one that scored zero,
    so past ``threshold`` this is an exit code and not a warning.
    """

    if not verdicts:
        return 0
    unevidenced = [verdict for verdict in verdicts if verdict.get("judge_status") == "not_judged"]
    if unevidenced:
        print(
            f"note: {len(unevidenced)} of {len(verdicts)} attempts were not judged because their record lacks "
            "required evidence; `check` says what is missing",
            file=sys.stderr,
        )
    unruled = [verdict for verdict in verdicts if not _ruled(verdict) and verdict.get("judge_status") != "not_judged"]
    if not unruled:
        return 0
    causes: dict[str, list[Any]] = {}
    for verdict in unruled:
        audit = (verdict.get("details") or {}).get("layered_audit") or {}
        process, answer = audit.get("process") or {}, audit.get("answer") or {}
        errors = [str(review["error"]) for review in process.get("reviews") or [] if review.get("error")]
        if answer.get("status") == "no_quorum" and answer.get("detail"):
            errors.append(str(answer["detail"]))
        for error in errors or [str(verdict.get("reason"))]:
            same = causes.setdefault(re.sub(r"[0-9A-Za-z_-]{16,}", "*", error)[:200], [0, error[:300]])
            same[0] += 1
    share = len(unruled) / len(verdicts)
    print(
        f"warning: the judge model gave no ruling on {len(unruled)} of {len(verdicts)} attempts ({share:.0%}). "
        "Run the same command again to judge those; the rest are kept.",
        file=sys.stderr,
    )
    for count, cause in sorted(causes.values(), key=lambda item: -item[0])[:3]:
        print(f"    {count}x {cause}", file=sys.stderr)
    if share < threshold:
        return 0
    print(
        f"error: that is over the {threshold:.0%} this run accepts (--max-unavailable). The verdicts were "
        "written, and the scores are not usable until those attempts are judged.",
        file=sys.stderr,
    )
    return 3


def _percent(value: Any) -> str:
    return "n/a" if value is None else f"{100 * float(value):.1f}%"


def _aggregate(args: argparse.Namespace, bundle: BenchmarkBundle) -> int:
    verdicts = _read_jsonl(args.verdicts)
    for verdict in verdicts:
        validate_schema(verdict, "benchmark_verdict.schema.json")
    summary = dict(aggregate_verdicts(bundle, verdicts))
    if not any(band.get("verdicts") for band in (summary.get("by_band") or {}).values()):
        summary.pop("by_band", None)
    overall = scores_over_all_tasks(bundle, verdicts)
    summary["over_all_tasks"] = overall
    _write_json(args.output, summary)
    print(
        f"{_count(summary['gradable_attempts'], 'graded attempt')}, "
        f"{_count(summary['successes'], 'strict success', 'strict successes')}"
    )
    if overall.get("available"):
        print(
            f"benchmark scores (a task without a graded attempt counts as zero): "
            f"strict success {_percent(overall['strict_success'])}, delivery {_percent(overall['delivery'])}, "
            f"answer match {_percent(overall['answer_match'])}"
        )
    else:
        print(f"scores over all tasks are not available: {overall.get('reason')}")
    print(f"written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
