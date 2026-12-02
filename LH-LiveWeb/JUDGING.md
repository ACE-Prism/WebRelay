# LH-LiveWeb grading protocol

This document describes how LH-LiveWeb attempts are graded. The judge in [`../judge/`](../judge/)
implements it. Grading uses only the recorded attempt and never visits the target websites.
Re-grading the same record therefore changes the result only through judge-model variation.

An attempt is graded on three layers, and each layer catches failures the others miss:

| Layer | Question | Decided by |
|---|---|---|
| Artifact | Does each declared deliverable file exist, and is it complete and of the right type? | Code |
| Process | Was the work done as required? Were values read on the named pages, is the deliverable built from them, and were no shortcuts taken? | Judge model, one ruling per requirement |
| Answer | Are the reported values right? | Judge model transcribes the values, and code compares them with the answer key |

## 1. Judge model and request settings

- Judge: `gpt-5.5` at `reasoning_effort: xhigh`, for every judge call. `judge_config.json` holds
  the settings.
- Each call allows up to 128,000 output tokens, with a 900 s timeout and at most 3 attempts.
- A single judge model rules on each requirement separately. The paper does not use a panel or a
  majority vote for LH-LiveWeb grading.
- Scores from different judge models or different prompts measure different things and should not
  be compared in the same table.

## 2. What the record must contain

The grader needs, for every step:

- the tool called and its arguments;
- the URL the browser was on;
- what the call returned, including the page text or serialized page shown to the agent.

It also needs every file the agent saved and the agent's final reply. Screenshots of the pages the
agent saw are attached to the requirement review (Section 4) and are used as a fallback in one
answer-layer check (Section 5). [`../judge/README.md`](../judge/README.md) gives the record
format and converts a simple step log into it.

**Evidence gate.** URLs, tool calls, and tool results are required. An attempt that has them for
some steps and not for others is judged, and its verdict notes the gap. An attempt in which one
of them is absent altogether is not judged on its content:

- If the attempt stopped through the model's own fault, it is graded as a failure with every
  requirement unmet and every value unreported. Model-owned causes include hitting the step limit,
  exceeding the output-token limit, overflowing the context, and producing unparseable output.
  The judge reads the step limit from the attempt's `limit_reached` status and the other causes
  from the error message the harness recorded.
- Infrastructure failures (browser, network, provider outage) leave the attempt *unjudged*. In the
  paper, unjudged attempts are counted as failures.

## 3. Artifact layer (code only)

This layer runs only when `expected_artifacts` is non-empty (63 tasks).

A deliverable is a file the agent saved that exists on disk. Empty files, partial downloads
(`.crdownload`, `.part`, `.tmp`, `.download`), and the agent's scratch notes are not deliverables.

The layer passes when every expected type is matched by at least one deliverable. These extensions
are accepted for each type:

| Expected | Accepted extensions |
|---|---|
| `image` | png, jpg, jpeg, webp, gif, svg, pdf (svg and pdf are rendered to PNG before they are shown to the judge) |
| `geojson` | geojson, json |
| `csv` | csv, zip, xlsx |
| `md` | md |

If this layer fails, the attempt is a failure regardless of the other two layers. It is the only
layer that can fail an attempt on its own. This layer checks only that the file exists and has the
right type. The process layer checks the file's content.

## 4. Process layer (judge model)

### Evidence shown to the judge

The judge receives the task goal, a short summary of the run (how many tool calls it made, which
hosts it observed, and how it ended), the final reply, and then every step in order. Each step
shows the call, its arguments, the URL, and what the call returned. After the steps come the
delivered files. Text files are inlined. Up to 8 images are attached: the delivered images first,
and then, while there is room, the most recent screenshots of the browser. An image larger than
2.5 MB is downscaled.

The total evidence is capped at 1,000,000 characters. When it must be shortened, long page text,
tool output, arguments, and file contents are cut first, and each cut is marked
`[... N of M characters not shown ...]`. A repeated identical page is written as `[same page text
as step K]`. A revisit to the same URL shows only the lines that were not there before. Steps are
never dropped.

### Requirement review (`prompts/1_process_requirement_review.txt`)

One call rules on every requirement in `rubric`. For each one, the judge returns a reason and then
`satisfied: true/false`. The prompt also contains the full `ranges_over` list and four reading
notes that settle questions the requirement wording leaves open:

1. **Which values a provenance requirement covers.** It covers the values the task asks for.
   Extra remarks, caveats, or self-computed figures do not decide it, unless the deliverable uses
   them in place of a requested value.
2. **What "the page the task names" is.** It is the page at the named address. Navigating to it,
   starting on it, or fetching it all count, and so does a redirect to a page about the same
   thing. The site's API or data endpoints, listings, indexes, search results, bulk downloads, and
   pages at other addresses do not count.
3. **The form of the deliverable.** The task goal decides it, not a format word in the
   requirement.
4. **Values inside the deliverable.** A value counts only if it can be read off exactly: printed
   in the image, or present as data in the delivered file or link. Bars, points, or slices without
   printed numbers do not count.

### Breadth count (`prompts/2_process_breadth_count.txt`)

A breadth requirement ("all N of the things the task ranges over are visited and read on their own
page ...") gets a separate call. The judge first rules on each entity in `ranges_over` one at a
time, then gives the count. Breadth earns partial credit of `verified / N`.

### Requirement kinds

Rubric requirements belong to five families: provenance, breadth, no shortcut, deliverable, and
intermediate state. Appendix E of the paper ("Rubric Templates") gives the templates.

- The breadth requirement is recognized by its wording, "all N of the things the task ranges
  over". It is scored as `verified / N` and reported separately from substance. 96 tasks have one,
  and 4 do not.
- Every other requirement is a pass/fail ruling with weight 1 in substance.

## 5. Answer layer

The answer key gives one field per entity and value. Each field has a type (number, percent,
money, date, string, or coordinate), a unit, and the resolution at which the page displays the
value. A field is either **fixed**, with an expected value and accepted alternatives, or
**volatile** (ratings, prices, counts), in which case only its definition is stored. A few fields
are **derived** from other fields, such as rankings. Field definitions are listed in
Appendix J of the paper ("Answer Keys").

The keys are in `cases.jsonl` under `judge_data.answer_key`, and `README.md` describes their
format. 91 tasks have a key. The other nine have no answer layer.

1. **Deliverable gate.** If a declared file is missing, every field counts as unreported.
2. **Read what was reported** (`prompts/3_answer_value_reader.txt`). The judge copies the reported
   value for each field without seeing the key.
   - Text deliverables are read once, and a value is kept only if code finds the judge's quote
     verbatim in the file.
   - Images (including rendered SVG and PDF, with their text layers) are read twice. A third read
     breaks disagreements.
   - Tasks without a saved file are read from the final reply, from what the agent entered on the
     tool site, and from the tool site's last pages.
3. **Find what the site showed** (`prompts/4_answer_evidence_finder.txt`). This step runs for
   volatile fields and for fixed values that do not match the key. A judge that does not see the
   reported answers looks for the value in the steps on the named site and quotes it. Code accepts
   the quote only if all four of these hold:
   - the quote appears in what that step returned and contains the value;
   - the step's content came from the named site;
   - the quote is about the right entity (its own page, its name or alias, or its page URL);
   - the agent did not write the value itself in the call's arguments.

   If a volatile value has no text evidence, the last two recorded screenshots of the entity's
   page are read (`prompts/5_answer_screenshot_check.txt`), or the same one twice if there is only
   one, and the value is used only if both readings agree. These screenshots are logged by the
   harness for auditing and are never shown to the agent.
4. **Compare.**
   - A fixed field is right if it matches the expected value, an accepted alternative, or the
     verified page value.
   - A volatile field is right only if it matches the verified page value.
   - A derived field is checked against values computed from the accepted inputs.
   - An unreported field is wrong.
   - Numbers are compared at the page's display resolution, coordinates within 1 km, and dates to
     the precision of the key. Text is compared after case-folding and removing punctuation and
     accents. The full rules are in the table "Comparison rules in the answer layer" in
     Appendix J of the paper.

Answer match is the fraction of key fields that are right.

## 6. Scores

For an attempt with verdicts on requirements R, where B is the breadth requirement:

- **substance** = (non-breadth requirements met) / (number of non-breadth requirements).
- **breadth** = verified entities / N. This is reported only.
- **answer match** = right key fields / all key fields.
- **delivery** = substance × answer match. This is partial credit.
- **strict success** (primary metric): the artifact layer passes (or is not required), substance
  is 1, and answer match is 1. Breadth does not decide success, because a value that is right and
  came from the named site already shows that the entity was read.

The nine tasks without an answer key have no answer match, and breadth takes its place. Their
delivery is substance × breadth, and strict success requires every requirement to be met, with
the breadth requirement met in full.

Benchmark scores count every task once. Strict success and delivery are means over the 100 tasks.
A task whose attempt was not judged counts as zero. The paper reports strict success as the
headline number, with delivery and answer match alongside it.

## 7. Notes on reliability

The first two points are measured in Appendix K of the paper ("Judges and Judging
Reliability"):

- Re-judging the same record with the same judge flips about 5% of strict verdicts.
- A second judge model (`gpt-6.1-sol`) agrees with `gpt-5.5` on 88% of strict verdicts (Cohen's κ
  0.74) and preserves the model ranking.
- With 100 tasks, the binomial 95% interval on one strict-success rate is roughly ±9 points.
  Compare two systems with a paired, per-task test.
