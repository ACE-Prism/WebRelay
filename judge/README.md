# The LH-LiveWeb judge

This package grades an attempt at an LH-LiveWeb task. It reads a record of what an agent did and
saved, and rules on three layers: whether the declared file exists (artifact), whether the work
was done as the task requires (process), and whether the reported values are right (answer).
[`../LH-LiveWeb/JUDGING.md`](../LH-LiveWeb/JUDGING.md) describes the protocol. This page is about
running it on your own agent.

Grading never opens a web page. It works only from the record, so the same record can be graded
again later, and the only thing that changes is the judge model's own variation.

## Install

Python 3.10 or later. From the repository root:

```bash
pip install ./judge
```

A delivered SVG is rendered before the judge model looks at it, which needs the cairo library
(`apt install libcairo2` on Debian and Ubuntu, `brew install cairo` on macOS).

## Grade your own agent

1. **Run the tasks** in your harness, as the top-level README describes: give the agent
   `task["goal"]`, start it on `task["start_url"]`, keep it inside `task["allowed_domains"]`, stop
   it after `task["max_steps"]` turns, and show it nothing from `judge_data`.
2. **Write a step log** while it runs: one JSON object per attempt, one per line of
   `run/steps.jsonl`. [The step log](#the-step-log) says what goes in it.
3. **Convert and check.** Neither command calls a model.

   ```bash
   python -m lh_liveweb_judge convert --benchmark LH-LiveWeb --steps run/steps.jsonl
   python -m lh_liveweb_judge check   --benchmark LH-LiveWeb --attempts run/attempts.jsonl
   ```

   `convert` writes `attempts.jsonl` and `artifacts.jsonl` beside the step log. `check` prints a
   line like this for each attempt:

   ```
   lh-042 (attempt-1): ok | 100 tool calls, 100 with a page URL; 55 on the named site; 3 files delivered; declared deliverable present
   ```

   Under it, `check` lists whatever would stop the attempt being judged, and whatever would cost
   it credit for a reason that is the record's and not the agent's. Fix those before paying for
   a judge.
4. **Judge.** The judge model is any model behind an OpenAI-compatible chat-completions endpoint
   that accepts images. The paper uses `gpt-5.5`.

   ```bash
   export JUDGE_MODEL_NAME=gpt-5.5
   export JUDGE_MODEL_URL=https://api.openai.com/v1
   export JUDGE_MODEL_API_KEY=...

   python -m lh_liveweb_judge judge --benchmark LH-LiveWeb --attempts run/attempts.jsonl --output run/verdicts.jsonl
   ```

   `--concurrency N` judges N attempts at once. Each verdict is saved as it arrives. If the run
   is interrupted, or the judge model fails on some attempts, run the same command again: it
   judges only the attempts that still have no ruling. `--rejudge` starts over.
5. **Aggregate.** It needs one attempt per task.

   ```bash
   python -m lh_liveweb_judge aggregate --benchmark LH-LiveWeb --verdicts run/verdicts.jsonl --output run/summary.json
   ```

`aggregate` prints the benchmark scores and writes them to `summary.json` under `over_all_tasks`:

| In the paper | In `summary.json` |
|---|---|
| Strict success | `over_all_tasks.strict_success` |
| Delivery | `over_all_tasks.delivery` |
| Answer match | `over_all_tasks.answer_match` |

Every task counts once there. A task with no graded attempt counts as zero, whether it was not
attempted or not judged. Applied to the verdicts behind the paper's main table, `aggregate` gives
the table's numbers.

The rest of `summary.json` describes the judging pass rather than the benchmark. `success_rate`
and the `mean_*` scores average over the attempts that were graded, `cases_attempted` and
`cases_graded` say how many tasks the verdicts cover, and `benchmark_health.answer_key` says how
often a value had to be backed by the trajectory and how often it was. The tasks run on live
sites, so report the evaluation date and the `benchmark_version` with any score.

## The step log

```json
{"task_id": "lh-042",
 "start": {"url": "https://www.geonames.org/search.html?q=Kamchatka+Peninsula", "title": "GeoNames", "page_text": "..."},
 "steps": [
   {"said": "Search GeoNames for the first volcano.",
    "tool": "navigate", "arguments": {"url": "https://www.geonames.org/search.html?q=Avachinsky"},
    "returned": "Navigated",
    "url": "https://www.geonames.org/search.html?q=Avachinsky",
    "title": "GeoNames", "page_text": "...",
    "screenshot": "screenshots/step-001.png"},
   {"tool": "run_js", "kind": "script", "wrote": "document.querySelector('#lat').textContent",
    "arguments": {"source": "document.querySelector('#lat').textContent"},
    "returned": "53.32082"},
   {"tool": "save", "kind": "file", "wrote": "{\"type\": \"FeatureCollection\", ...}",
    "arguments": {"name": "volcanoes.geojson", "data": "{\"type\": \"FeatureCollection\", ...}"},
    "returned": "saved"}
 ],
 "final_reply": "The map is in volcanoes.geojson ...",
 "status": "completed",
 "files": [{"path": "files/volcanoes.geojson"}]}
```

The last two steps are what a harness would log whose script tool is called `run_js` and whose
file tool is called `save`. They show `kind` and `wrote`, which are explained below.

| Field | What it is |
|---|---|
| `task_id` | The task attempted, `lh-001` to `lh-100`. |
| `steps` | One entry per tool call, in the order the calls were made. |
| `steps[].tool`, `arguments` | The tool the agent called and what it sent. |
| `steps[].returned` | What came back other than the page: "Clicked element 12", a script's return value, a file's contents. |
| `steps[].url`, `title`, `page_text` | The page the browser was on after the call, as the agent was shown it. Leave them out for a call that shows no page. The step then counts as on the page of the step before. |
| `steps[].kind` | `browser` (the default), `script` or `file`. See below. |
| `steps[].wrote` | The text this call put into the page or into a file. See below. |
| `steps[].said` | What the agent wrote before making the call. Optional. |
| `steps[].status` | `ok` (the default) or `error`. |
| `steps[].screenshot` | An image of the page after the call. Optional, and worth logging. The requirement review is shown the most recent ones, and a value that moves and has no text evidence is read from the screenshot of its page. |
| `start` | The page the agent was shown before its first call, if any: `url`, `title`, `page_text`, `screenshot`. |
| `final_reply` | What the agent answered when it stopped. |
| `status` | How the run ended: `completed` (the default), `limit_reached`, `timeout`, `blocked`, `runtime_error` or `cancelled`. `error` holds the message of a run that failed. |
| `files` | Every file the agent saved: `path`, and `source`, which is `download` for a file the browser downloaded and `filesystem` (the default) for one the agent wrote. |
| `attempt_id`, `model`, `harness` | Optional. `attempt_id` must be unique within the file. |

Paths are relative to the folder `steps.jsonl` is in. `attempts.jsonl` and `artifacts.jsonl` are
written into that folder.

### What a harness has to get right

Four things decide whether an attempt is graded for what the agent did. `check` reports on each.

**Give the page separately from what the call returned.** The judge works out where the run was
at each step, and whether a value was shown by the site the task names, from the page that
follows each call. A page pasted into `returned` is read as tool output on whatever page came
before. If your harness shows the agent a page only when it asks for one (a snapshot tool, say),
put the page on that step.

**Record the URL of every page.** A step with no page keeps the URL of the step before it, so
not every step needs one. A record in which no step has a URL cannot be judged.

**Say which calls run scripts and which touch files (`kind`).** What a script returns is the
script's own computation, and what a file tool returns is the agent's own file. Neither is taken
as the site showing a value the way a page is: a value read back from the agent's notes is not
evidence, and a value a script computed cannot stand in for one the answer key holds. The judge
knows these calls by name: `evaluate` for a script, and `read_file`, `write_file`,
`replace_file`, `list_files`, `upload_file` and `save_as_pdf` for files. A tool with another name
is graded as an ordinary browser call unless its steps say `"kind": "script"` or
`"kind": "file"`.

**Say what the agent wrote (`wrote`).** A value the agent typed, scripted or saved is not evidence
that the site showed it. For a task with no file to deliver, what the agent entered on the tool
site is also where its values are read from. The judge finds that text in arguments named `text`,
`script`, `content`, `value`, `code`, `expression`, `keys`, `body`, `function`, `js` or
`javascript`. If your tool calls it something else (`input`, `source`, `data`), give the same text
as `wrote` on the step.

We measured how much `kind` and `wrote` matter on 1,060 recorded attempts, after renaming their
tools and arguments to names the judge does not know. With `kind` and `wrote` given, the outcome
and the scores were the same as on the original records for all 1,060. Without them the scores
changed for 36 attempts, in both directions, and `check` warned about
1,050 of the 1,060 records.

### Coming from an existing harness

Most harnesses keep a list of chat messages in the OpenAI tool-calling shape, and a step log is a
walk over it. Each tool call of each assistant message is a step, the tool message with the same
id is what it returned, and the assistant's text before the call is `said`. What the message list
usually does not hold is the page, so the adapter needs the harness's own observation of the
browser after each call: the URL, the title, and the text or accessibility tree it showed the
model.

| A harness that | Maps to |
|---|---|
| returns the page inside each tool result | split it: the page into `url`, `title`, `page_text`; the rest into `returned` |
| shows the page in the next user message | put that page on the step before it |
| has one tool with an `action` argument | use the action as `tool`, so that script and file actions can be told apart |
| runs several browser operations in one call | log each operation as its own step |
| saves files outside the working folder | copy them under the record's folder and list them in `files` |

The converter and the checks were run on records from the harness the paper uses. An adapter for
another harness is yours to write and to test, and `check` is there to test it against.

## Writing records directly

A harness can write `attempts.jsonl` and `artifacts.jsonl` itself. The schemas are in
[`lh_liveweb_judge/schemas/`](lh_liveweb_judge/schemas) (`trajectory.schema.json`,
`artifact.schema.json`), and `check` validates against them. Two conventions are not in the
schemas:

- A page goes in the tool result that follows the call, as a block of lines:
  `<browser_observation>`, `URL: ...`, `Title: ...`, the page text, `</browser_observation>`.
  Text outside the block is what the call returned.
- Script and file tools carry the names above.

## Reading a verdict

`verdicts.jsonl` has one line per attempt. A verdict looks like this, with long values shortened:

```json
{"task_id": "lh-042", "rollout_id": "attempt-1", "judge_status": "completed",
 "outcome": "success", "final_success": true, "reason": "all_layers_clean",
 "scores": {"rubric_coverage": 1.0, "gold_match": 1.0},
 "details": {"layered_audit": {
   "artifact": {"required": true, "passed": true, "missing_types": []},
   "process": {
     "reviews": [{"model": "gpt-5.5", "rubrics": [{"index": 0, "satisfied": true, "reason": "..."}]}],
     "breadth_counts": [{"index": 1, "declared": 13, "verified": 13,
                         "per_item": [{"name": "...", "own_page": true}], "reason": "..."}],
     "clauses": [{"index": 0, "kind": "causal", "weight": 1.0, "earned": 1.0, "clause": "..."}]},
   "answer": {
     "match": 1.0,
     "fields": [{"field_id": "...", "status": "matches_key", "correct": true, "reported": "...",
                 "expected": "...", "page": null, "evidence_step": null, "evidence_quote": null}]},
   "composition": {"substance": 1.0, "delivery": 1.0}}}}
```

| Field | What it is |
|---|---|
| `final_success` | Strict success: the artifact layer passes, every substantive requirement is met, and every key value is right. |
| `outcome`, `reason` | `success`, `partial`, `failure` or `not_judged`, and why. |
| `scores.rubric_coverage` | The process score, with partial credit for breadth. |
| `scores.gold_match` | Answer match: the share of key values that are right. |
| `details.layered_audit.artifact` | Which declared files were found. |
| `details.layered_audit.process` | The ruling and the reason for each requirement (`reviews`), the breadth count per entity (`breadth_counts`), and the per-requirement scores (`clauses`). |
| `details.layered_audit.answer` | For each key field: what the attempt reported, what the key or the page says, whether it is right, and the evidence it rests on. |
| `details.layered_audit.composition` | `substance` and `delivery`. |
| `judge_status` | `completed`, `not_judged` (the record lacks required evidence) or `judge_error` (the judge model could not be reached or did not answer usably). |

## Settings

| Variable | Default | What it does |
|---|---|---|
| `JUDGE_MODEL_NAME` | | The judge model. Required. |
| `JUDGE_MODEL_URL` | | Base URL of its OpenAI-compatible endpoint. Required. |
| `JUDGE_MODEL_API_KEY` | | The key for it. Required. |
| `JUDGE_MAX_TOKENS` | 128000 | Output tokens allowed per call. Lower it for a model with a smaller limit. |
| `JUDGE_MAX_EVIDENCE_CHARS` | 1000000 | Characters of evidence per prompt. Longer evidence is shortened, and every cut is marked. |
| `JUDGE_IMAGE_MAX_IMAGES` | 8 | Images attached to the process prompt. |
| `JUDGE_IMAGE_MAX_BYTES` | 2500000 | An image larger than this is downscaled. |

[`../LH-LiveWeb/judge_config.json`](../LH-LiveWeb/judge_config.json) holds the judge's own
settings, including `reasoning_effort`, which is sent with every call. If your judge model does
not take that field, pass a copy of the file without it as `--judge-config`. Scores from another
judge model or other settings are another measurement and should not share a table with the
paper's.

An attempt takes about four judge calls: one for the requirements, one for the breadth count, one
to three to read the delivered values, and one more when a value has to be looked up in the
trajectory. The first two carry the whole run, which for a long attempt is several hundred
thousand characters.

When the endpoint refuses a request, the reason it gave is printed at the end of the run and
recorded in the verdict.

## What is in the package

| Module | What it does |
|---|---|
| `layered_web.py` | The three layers and how they compose into a verdict. |
| `lh_evidence.py` | The judge's view of a run, and the process prompts. |
| `lh_answer.py` | The answer layer: reading reported values, checking evidence, comparing with the key. |
| `lh_values.py` | Comparing values: numbers, dates, money, coordinates, text. |
| `scoring.py` | Scoring requirements and the artifact check. |
| `artifacts.py` | Which saved files count, and rendering them for the judge. |
| `record.py` | `convert` and `check`. |
| `engine.py`, `evidence_gate.py` | Running the judge over attempts, and the evidence a record must carry. |
| `aggregate.py`, `benchmark_scores.py` | Scores from verdicts. |
| `client.py`, `review.py` | The judge model's endpoint, and parsing its rulings. |
| `benchmark.py`, `cli.py` | Loading the benchmark folder, and the command line. |

## License

MIT. See [`LICENSE`](LICENSE).
