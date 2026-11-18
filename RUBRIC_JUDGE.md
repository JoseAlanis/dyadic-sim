# LLM rubric judge (MADRS, GAD-7, OASIS)

An automatic assessor that rates the patient's symptoms in a saved session,
**one questionnaire item at a time**, from the published scoring anchors. It is
a second, independent scoring approach next to MADRS-BERT; neither depends on
the other, and the MADRS-BERT pipeline is unchanged.

Research use only. The ratings are automatic estimates on synthetic
transcripts. They are not clinical assessments, and synthetic experiments
cannot establish clinical validity.

## Instruments

| key | instrument | items | per-item range | window | source |
|---|---|---|---|---|---|
| `madrs` | MADRS (depression) | 10 | 0–6, anchors at 0/2/4/6 | current state | Montgomery & Åsberg (1979) |
| `gad7` | GAD-7 (generalized anxiety) | 7 | 0–3 | last 2 weeks | Spitzer et al. (2006) |
| `oasis` | OASIS (anxiety severity and impairment) | 5 | 0–4 | past week | Norman et al. (2006) |

The anchor text is transcribed in `dyadic_sim/scoring/rubric_judge/rubrics.py`.
MADRS scores 1, 3 and 5 follow the instrument's convention of falling between
two anchors. Check the anchors against a licensed copy before any formal use.

Sources:

- Montgomery, S. A., & Åsberg, M. (1979). A new depression scale designed to
  be sensitive to change. *British Journal of Psychiatry*, 134, 382–389.
- Spitzer, R. L., Kroenke, K., Williams, J. B. W., & Löwe, B. (2006). A brief
  measure for assessing generalized anxiety disorder: the GAD-7. *Archives
  of Internal Medicine*, 166(10), 1092–1097.
- Norman, S. B., Cissell, S. H., Means-Christensen, A. J., & Stein, M. B.
  (2006). Development and validation of an Overall Anxiety Severity And
  Impairment Scale (OASIS). *Depression and Anxiety*, 23(4), 245–249.

MADRS item 1 (*apparent sadness*) is rated from observation of the patient. A
transcript has nothing to observe, so the item is always `not_assessable`
(`observer_rated_item`) and is never sent to the model. As a result the MADRS
`complete_total` is never available; use `partial_total` with `n_scored`.

## How it differs from MADRS-BERT

| | MADRS-BERT (`scoring/pipeline.py`) | rubric judge (`scoring/rubric_judge/`) |
|---|---|---|
| method | fine-tuned BERT regressor per topic, on German-translated turn pairs | instruction-following LLM reading the whole session against item anchors |
| instruments | MADRS topics (9, Traurigkeit covering items 1 and 2) | MADRS, GAD-7, OASIS items |
| no evidence | topic has no relevant turn → no score | explicit `not_assessable` with a reason |
| evidence | relevant turns selected by lexicon + embeddings | verbatim patient quotations, checked automatically |
| output | continuous 0–6 per topic | integer per item, evidence status, quotes, rationale |

Where both rate the same MADRS item on the same 0–6 scale, the evaluation pairs
them per session (`BERT_TOPIC_TO_ITEM` in `experiments/rubric_judge_eval/metrics.py`).
Neither rater is a reference standard. GAD-7, OASIS and MADRS scores are never
converted into one another.

## Input

A dyadic-sim session directory (or its `transcript.jsonl`): `transcript.jsonl`
rows with `patient_text` and `therapist_text`, and `metadata.json` with
`initial_patient_prompt`. The utterances are put back in speaking order and
rendered as `[PATIENT t3] …` / `[THERAPIST t3] …`. Only patient lines are
evidence. Therapist lines are context for short answers; `--context-mode
patient_only` drops them.

## Output

`<output>/<session_id>/rubric_scores.json`, with one entry per item:

```json
{"instrument": "madrs", "item": "reduced_sleep", "item_number": 4,
 "outcome": "scored",                       // scored | not_assessable | error
 "evidence_status": "reported",             // reported | denied | not_mentioned
 "score": 4, "score_label": 4,              // score_label is "not_assessable" when unscored
 "not_assessable_reason": null,             // not_mentioned | insufficient_detail | observer_rated_item
 "quotes": ["I wake at 3am most nights"],
 "quote_checks": [{"quote": "...", "grounded": true, "turns": [5]}],
 "all_quotes_grounded": true,
 "rationale": "...", "attempts": 1, "validation_notes": [], "error": null,
 "raw_responses": ["..."]}
```

Each instrument also has a `summary`: counts per outcome, the
`not_assessable_reasons`, `partial_total` (the sum over scored items only, with
nothing imputed), `complete_total` (only when every item was scored) and the
number of items whose quotes were not found. The file also records
`provenance`: the model, provider, Ollama digest, quantization, temperature,
seed, judge config, prompt version and prompt fingerprint. A run writes
`items.csv` next to the JSON files.

### Evidence rules (enforced by validation, not only requested)

- `not_mentioned` → `not_assessable`. Missing evidence is never scored as
  absence. A model that scores it anyway is asked again. On the last attempt the
  answer is turned into `not_assessable` and the change is recorded in
  `validation_notes`.
- `denied` → the lowest score, with a quote of the denial. An explicit denial
  counts as evidence.
- `reported` → an integer in range with at least one quote, or
  `not_assessable` (`insufficient_detail`) when the description is too vague to
  place on the anchors.
- Malformed JSON, out-of-range or fractional scores, and missing quotes are
  rejected and retried with the reason (`--max-attempts`, default 3). Transport
  or model failures, and answers that never validate, become `outcome: "error"`.
  An error is a failure of the judge and is never treated as a rating.
- Quotes are checked verbatim against patient utterances. The check ignores
  case, whitespace and quote style, and lets `...` join parts of one line.
  Ungrounded quotes are flagged and kept as the model gave them, so grounding
  can be measured.

## Run

```bash
# rate sessions (cached: an identical model/prompt/config is not re-run)
uv run dyadic-sim rubric-judge --session-path data/sessions/session_X
uv run dyadic-sim rubric-judge --sessions-dir data/sessions --limit 5 --experiment-name try

# synthetic evaluation: seeded stratified sample, metrics, report
uv run dyadic-sim evaluate-rubric-judge --base-case no_complaint --per-cell 3 \
    --generation-version 5 --experiment-name pilot --dry-run      # show the sample
uv run dyadic-sim evaluate-rubric-judge --base-case no_complaint --per-cell 3 \
    --generation-version 5 --experiment-name pilot \
    --madrs-bert-dir data/results/symptom_scores/pilot            # optional pairing
```

The evaluation writes `data/results/rubric_judge_eval/<experiment>/`:
`report.md`, `summary.json`, `items_long.csv`, `evidence_audit_sample.csv` and
the per-session ratings. For the MADRS-BERT pairing, first run
`dyadic-sim evaluate-session-symptoms` on the same sessions with an
`--experiment-name`, then pass that output directory.

### What the evaluation measures

Each session's condition is the PHQ-9 frequency anchor the patient model was
told to portray (0 = control, 1 = several days, 2 = more than half the days,
3 = nearly every day). This is **experimental ground truth about the
stimulus**, not a clinical rating. Whether the patient actually voiced the
symptom is itself measured (`reported_rate`), not assumed. PHQ-9 symptoms map
onto items through `PHQ_TARGETS` in `experiments/rubric_judge_eval/design.py`.
Several of those mappings are only partial, and psychomotor change has no MADRS
item.

- **Dose-response**: target-item score by injected level (Spearman over scored
  sessions, bootstrap 95% CI over sessions), the reported-rate per level, and
  whether the level means are non-decreasing.
- **Specificity**: in single-symptom sessions, how often off-target items are
  elevated (scored above the minimum, over all off-target judgements) compared
  with the same items in controls. Some off-target elevation may be real
  leakage by the patient model; the share backed by grounded quotes helps tell
  the two apart.
- **Null controls**: in sessions with nothing injected, how often items are
  elevated, the reported/denied/not-mentioned mix, and elevated items without
  grounded quotes.
- **Evidence grounding**: the share of quotes found verbatim in patient speech.
  Whether a grounded quote *supports* its item is not checked automatically.
  `evidence_audit_sample.csv` is a seeded sample with blank reviewer columns
  for checking by hand.
- **Assessability**: the outcome mix and `not_assessable` reasons per item,
  split into target, off-target and control rows.
- **MADRS-BERT vs judge**: for paired sessions and MADRS items, which rater
  scored, Spearman, mean absolute difference, and agreement within 1 point.

Don't mix generator versions in one analysis; `--generation-version` filters,
and the CLI warns when a sample mixes versions.

## Configure the model

`--model` (or `RUBRIC_JUDGE_MODEL`), `--provider` (or `RUBRIC_JUDGE_PROVIDER`):

- `ollama` (default): any local model; the default is `qwen2.5:14b`. Prefer a
  family different from the generator recorded in session metadata. The CLI
  warns when the judge model matches a generator model. `--base-url` or
  `OLLAMA_BASE_URL` sets the endpoint.
- `openai` (any OpenAI-compatible endpoint; `OPENAI_API_KEY`, optional
  `--base-url`) and `anthropic` (`ANTHROPIC_API_KEY`): opt-in and paid, and
  they send synthetic transcripts off the machine.

`--temperature` (default 0), `--seed` (default 1234; passed to Ollama/OpenAI),
`--max-tokens`, `--instruments`, `--context-mode`, `--max-attempts`. Programmatic
use: build a `RubricJudge(build_backend(BackendConfig(...)), RubricJudgeConfig(...))`,
or pass any object that implements `JudgeBackend`.

## Limitations

- The instruments were designed for self-report (GAD-7, OASIS) or a structured
  clinical interview (MADRS), not for an unstructured conversation. Many items
  are legitimately `not_assessable` in a 10-turn session, and their time
  windows (past week, two weeks) are rarely stated.
- The validation is synthetic only. Injected levels are PHQ-9 frequency anchors
  given to a language model, not clinician ratings, and the patient model may
  not express what it was given. Agreement with MADRS-BERT is agreement between
  two automatic raters, not accuracy.
- Quote grounding is lexical. It catches invented quotations but not quotations
  that are real yet don't support the item.
- Local-model determinism depends on the serving stack. Temperature 0 and a
  seed are recorded, but GPU kernels and Ollama versions can still change
  outputs. The model digest is recorded so runs can be matched.
- Prompts are English. Translated or non-English transcripts are untested.
- Before any clinician-based calibration: clinician ratings of a session
  sample on the same instruments, an inter-rater reliability baseline, review
  of the evidence-audit sample, and per-item calibration of judge scores
  against clinician scores.
