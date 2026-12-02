# WebRelay: Plan-First Synthesis of Verifiable Long-Horizon Tasks for Browser Agents

<p align="center">
  <a href="https://ace-prism.github.io/WebRelay/"><b>Project page</b></a> ·
  <a href="LH-LiveWeb/"><b>LH-LiveWeb tasks</b></a> ·
  <a href="judge/"><b>Judge</b></a> ·
  <a href="https://huggingface.co/ACEPrism/WebSeeker"><b>Model weights</b></a> ·
  <a href="https://arxiv.org/abs/2612.02298"><b>Paper</b></a> ·
  <a href="https://huggingface.co/papers/2612.02298"><b>HF Paper</b></a>
</p>

<p align="center">
  <img src="assets/images/framework.png" width="100%" alt="WebRelay overview: typed information-flow graph, plan-first task synthesis, verified teacher trajectories, and the LH-LiveWeb benchmark">
</p>

Long-horizon browser tasks require agents to gather live evidence across websites, carry
intermediate values across steps, and synthesize structured artifacts. An agent can instead rely
on parametric knowledge and produce a plausible but unsupported result, and answer-only grading
does not catch this.

- **WebRelay** is a plan-first, phrase-last synthesis framework. It locks cross-site routes,
  deliverables, and trajectory-checkable requirements over a 517-site typed information-flow
  graph before a language model chooses entities and phrases goals, yielding 3,549 tasks.
- **LH-LiveWeb** is a benchmark of 100 human-audited live-web tasks across 100 distinct hosts. It
  is graded on artifact, process, and answer layers from recorded trajectories and screenshots,
  with page-grounded, drift-tolerant answer keys.
- **BrowseHarness** is the browser infrastructure used for execution, training, and evaluation.

This repository hosts the project page, the LH-LiveWeb tasks with their answer keys, and the judge
that grades an attempt.

## Results at a glance

Strict success, delivery, and answer match on LH-LiveWeb (%). All models run in BrowseHarness
with a 150-step budget and are judged by `gpt-5.5`.

| Model | Strict success | Delivery | Answer match |
|---|---:|---:|---:|
| gpt-6-astra | 70.0 | 86.6 | 94.0 |
| claude-opus-5.5 | 64.0 | 79.4 | 88.4 |
| kimi-k3.1-pro | 62.0 | 80.6 | 89.7 |
| qwen3.8-max | 58.0 | 80.9 | 91.2 |
| deepseek-v4.1-flash | 52.0 | 78.0 | 90.8 |
| glm-5.3-flash | 46.0 | 69.7 | 80.8 |
| gemini-4-argon | 45.0 | 66.7 | 77.2 |
| *Frontier mean* | 56.7 | 77.4 | 87.4 |
| Qwen3.5-9B (base) | 10.3 | 26.7 | 50.0 |
| Qwen3.5-9B + SFT (ours) | 35.0 | 53.3 | 68.6 |
| Qwen3.5-27B (base) | 14.7 | 38.5 | 60.1 |
| Qwen3.5-27B + SFT (ours) | 57.3 | 72.7 | 81.7 |

Answer-only grading would overstate frontier strict success by 18 to 33 percentage points. The
[project page](https://ace-prism.github.io/WebRelay/) has the full leaderboard (breadth bands, difficulty tiers, harness
comparison, cross-benchmark transfer) and one recorded trajectory that can be stepped through.

## What is in this repository

| Path | Contents |
|---|---|
| [`LH-LiveWeb/cases.jsonl`](LH-LiveWeb/cases.jsonl) | The 100 tasks: goal, start URL, host allow-list, and step budget, plus the rubric, entity list, and answer key used for grading |
| [`LH-LiveWeb/JUDGING.md`](LH-LiveWeb/JUDGING.md) | The grading protocol |
| [`LH-LiveWeb/prompts/`](LH-LiveWeb/prompts) | The five judge prompts, verbatim |
| [`LH-LiveWeb/cases.schema.json`](LH-LiveWeb/cases.schema.json) | JSON Schema for one line of `cases.jsonl` |
| [`LH-LiveWeb/README.md`](LH-LiveWeb/README.md) | Field-by-field description of the task and answer-key format |
| [`judge/`](judge) | The judge: a Python package that grades a recorded attempt and aggregates benchmark scores |
| [`judge/README.md`](judge/README.md) | How to record an attempt in your own harness and grade it |
| `index.html`, `styles.css`, `script.js`, `leaderboard-data.js`, `assets/` | The project page |

The fine-tuned Qwen3.5-9B and Qwen3.5-27B weights (the two `+ SFT` rows above) are on Hugging
Face at [ACEPrism/WebSeeker](https://huggingface.co/ACEPrism/WebSeeker).

Not included: BrowseHarness, and trajectories other than the one shown on the project page.

## Quick start

**1. Get the tasks and install the judge.** Python 3.10 or later.

```bash
git clone https://github.com/ACE-Prism/WebRelay.git
cd WebRelay
pip install ./judge
```

The **Benchmark** button on the project page opens the same `LH-LiveWeb/` folder.

**2. Load a task.**

```python
import json

with open("LH-LiveWeb/cases.jsonl") as f:
    cases = [json.loads(line) for line in f]

case = cases[0]
task = case["task"]                      # everything the agent is allowed to see
print(case["task_id"], task["start_url"])
print(task["goal"])
print(task["allowed_domains"], task["max_steps"])

rubric = case["judge_data"]["rubric"]    # for the grader only; never show it to the agent
```

**3. Run your agent.** Any browser-agent harness can be used.

- Give the agent `task["goal"]`, open `task["start_url"]`, block navigation outside
  `task["allowed_domains"]` (a leading `*.` matches any subdomain), and stop after
  `task["max_steps"]` turns.
- Do not show the agent anything from `judge_data`.
- Record every step (tool call, arguments, current URL, and what the call returned), every file
  the agent saved, and its final reply. Grading works only from this record. The simplest way is
  a step log, one JSON object per attempt, described in [`judge/README.md`](judge/README.md#the-step-log):

```json
{"task_id": "lh-042",
 "steps": [{"tool": "navigate", "arguments": {"url": "https://..."}, "returned": "Navigated",
            "url": "https://...", "title": "...", "page_text": "..."}],
 "final_reply": "...",
 "files": [{"path": "files/volcanoes.geojson"}]}
```

**4. Grade the record.** The judge model is any model behind an OpenAI-compatible endpoint that
accepts images. The paper uses `gpt-5.5`.

```bash
export JUDGE_MODEL_NAME=gpt-5.5
export JUDGE_MODEL_URL=https://api.openai.com/v1
export JUDGE_MODEL_API_KEY=...

python -m lh_liveweb_judge convert   --benchmark LH-LiveWeb --steps run/steps.jsonl
python -m lh_liveweb_judge check     --benchmark LH-LiveWeb --attempts run/attempts.jsonl
python -m lh_liveweb_judge judge     --benchmark LH-LiveWeb --attempts run/attempts.jsonl --output run/verdicts.jsonl
python -m lh_liveweb_judge aggregate --benchmark LH-LiveWeb --verdicts run/verdicts.jsonl --output run/summary.json
```

`convert` turns the step log into the record the judge reads. `check` says, without calling a
model, whether each attempt can be judged and what in the record would cost it credit. `judge`
writes one verdict per attempt, and `aggregate` prints the benchmark's strict success, delivery,
and answer match.

[`judge/README.md`](judge/README.md) explains how to map an existing harness onto the step log,
and [`LH-LiveWeb/JUDGING.md`](LH-LiveWeb/JUDGING.md) describes what the judge does.

The tasks run on live websites, so values change over time. Report the evaluation date and the
benchmark version (`LH-LiveWeb/benchmark.json`) with any result.

## Grading in brief

| Layer | Question | Decided by |
|---|---|---|
| Artifact | Does each declared deliverable file exist, and is it complete and of the right type? | Code |
| Process | Was the work done as required: values read on the named pages, the deliverable built from them, no shortcuts? | Judge model, one ruling per rubric requirement |
| Answer | Are the reported values right? | Judge model transcribes the values; code compares them with the answer key |

- **Substance**: non-breadth requirements met / number of non-breadth requirements.
- **Answer match**: right key fields / all key fields.
- **Delivery**: substance × answer match.
- **Strict success** (primary metric): the artifact layer passes or is not required, substance
  is 1, and answer match is 1.

## Citation

```bibtex
@article{xu2026webrelay,
  title   = {{WebRelay}: Plan-First Synthesis of Verifiable
             Long-Horizon Tasks for Browser Agents},
  author  = {Xu, Chenting and Peng, Chuang and Guo, Zilin and
             Lin, Qiang and Liu, Yichen and Yao, Tiankuo and
             Li, Mingqian and Ma, Zheng and Wu, Zehuan and
             Lu, Lewei and Xu, Dan},
  journal = {arXiv preprint arXiv:2612.02298},
  year    = {2026}
}
```

## License

LH-LiveWeb tasks and judge data are released under CC BY 4.0; see
[`LH-LiveWeb/LICENSE`](LH-LiveWeb/LICENSE). The judge code is released under the MIT license; see
[`judge/LICENSE`](judge/LICENSE). The websites named in the tasks belong to their owners, and
their content remains subject to the owners' terms.
