# dyadic-sim

Simulated therapy sessions between two LLM agents, a therapist and a patient.
Each agent is given a written prior, and the two take turns over a shared
transcript. A patient prior can carry a PHQ-9 symptom at a stated frequency, so
sessions can be generated with a known difference between conditions. Saved
sessions can then be scored for symptom expression.

dyadic-sim is a research instrument. It does not provide therapy and is not a
clinical tool.

## About

| | |
|---|---|
| CI | [![tests](https://github.com/JoseAlanis/dyadic-sim/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/JoseAlanis/dyadic-sim/actions/workflows/tests.yml) |
| Meta | [![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE) [![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml) |

## How a session works

- **Priors.** The therapist prior is `config/priors/therapist/base.yaml` plus an
  orientation variant (`variants/cbt.yaml`). A patient prior is a case file in
  `config/priors/patient/cases/`, written in the patient's own voice; a symptom
  block can be added per condition.
- **Turns.** The therapist opens with a fixed line. On each turn the patient
  answers and the therapist replies. Each agent receives its prior as the system
  prompt and the conversation so far, in the order it was spoken.
- **Speech only.** Both priors ask for spoken words only, and every recorded turn
  is cleaned of stage directions, role labels and wrapping quotes. When cleaning
  changes a turn, the original text is kept alongside.
- **Record.** Each session is written to `data/sessions/<session_id>/`:
  `transcript.jsonl` (one row per turn: the patient line and the therapist
  reply), `metadata.json` (models, case, injected symptom levels, opening line,
  `generation_version`), a PDF transcript, and a versioned `records/` call
  journal containing rendered inputs and original model responses. A session
  can only be continued by the generator version that started it.

## Install

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com/).

```bash
git clone https://github.com/JoseAlanis/dyadic-sim.git
cd dyadic-sim
uv sync
ollama pull mistral-nemo
```

## Models

`config/models.yaml` lists the models per provider and the default role
assignments. Only Ollama is enabled, so sessions stay on the machine. Agents for
Anthropic and OpenAI exist in `agents/`; to use one, uncomment its provider
block and put the API key in `.env` (see `env.example`). Transcripts are then
sent to that provider. Use one provider per experiment.

## Run

```bash
# one session
uv run python run.py --therapist mistral-nemo --patient mistral-nemo \
  --case no_complaint --orientation cbt --turns 10
uv run python run.py --list-cases
uv run python run.py --resume data/sessions/<session_id> --additional-turns 5

# a symptom-injection batch: per run, one control and one session per symptom
uv run python run_symptom_experiments.py --therapist mistral-nemo --patient mistral-nemo \
  --case no_complaint --injection active_only --repeats 10 --prefix <prefix>
```

Batch sessions are named `<prefix>_<case>_<symptom>_run_<n>`, which is how the
analysis tools group them. `--symptoms`, `--frequency`, `--start-run`,
`--no-control` and `--control-only` are described in `--help`.

## Record, replay, verify, and resume

New sessions automatically record every patient and therapist request. The
existing generation commands and experiment runners use the same pipeline.

```bash
# Generate with an optional output directory and sampling settings.
uv run dyadic-sim run --therapist mistral-nemo --patient mistral-nemo \
  --case no_complaint --orientation cbt --turns 3 \
  --output-dir data/sessions --temperature 0.7 --max-tokens 300

# Inspect the expanded, exact provider inputs and raw responses, offline.
uv run dyadic-sim session-records data/sessions/<session_id> --mode inspect

# Reconstruct chronological speech from stored responses, with no LLM calls.
uv run dyadic-sim session-records data/sessions/<session_id> --mode replay

# Send the original inputs again using locally configured provider credentials.
uv run dyadic-sim session-records data/sessions/<session_id> --mode verify

# Continue from saved state; the directory can have any configured parent.
uv run dyadic-sim run --resume data/sessions/<session_id> --additional-turns 2
```

Replace `<session_id>` with the saved session identifier. Inspection and replay
explicitly print session content. Normal generation prints progress only; add
`--show-transcript` to print speech. Verification reports call order, turn,
role, and an exact-text `matches` flag, without printing responses. It exits 0
when all completed calls match, 1 for differences, and 2 for invalid records.
Pending calls have no original response and are excluded from verification.
Each verification call uses its original recorded history, even when an
earlier verification response differs. Verification leaves all records intact.

`records/manifest.json` uses `schema_version: 1`. It stores the original session
identity and metadata, generation version, opening, rendered system prompts,
provider/model identifiers, history window, and sampling settings. System
prompts are saved once with SHA-256 references. Ordered `call_000001.json`,
`call_000002.json`, etc. store the turn, agent role, request, request hash,
response and response hash, token usage, and timestamps. Histories remain
explicit to preserve the exact message roles, ordering, whitespace, and empty
messages supplied to the model. Hashes use canonical JSON (sorted object keys;
array ordering and string contents are preserved). Inspection expands prompt
references into the exact payload passed to the provider SDK. Raw responses
retain whitespace; replay uses the existing speech-cleaning contract.

A request is committed before contacting the model; its response is committed
before starting the next call. JSON and transcript writes use a flushed
temporary file followed by atomic replacement. Loading validates schemas,
hashes, call order, history against preceding responses, metadata, and
transcript consistency. A missing transcript suffix can be recovered from
completed call pairs. Contradictory, corrupted, or missing call records fail
validation rather than silently regenerating completed work.

Resume uses the saved system prompts, model/provider, settings, and history
window, so it needs neither the original case files nor a supplied graph
profile. New sampling arguments are ignored after settings have been saved.
`--additional-turns` counts new complete patient/therapist pairs after recovery;
a saved patient response in an unfinished pair is reused. Fully completed pairs
awaiting a transcript write are recovered before counting additional turns.
An interrupted request with no saved response is retried using its stored
payload. If a provider completed a request but its response never reached the
journal, that request may run again; the provider cannot be assumed to offer
exactly-once execution. Use one writer per session.

`--seed` is optional for OpenAI/Ollama and is rejected for Anthropic. A seed does
not guarantee identical output: model aliases, server versions, hardware, and
provider sampling can change results. Endpoints, SDK credentials, headers,
and environment configuration are excluded from records. Credential guards
reject recognized credential fields and configured secrets accidentally placed
in record content. Records still contain the complete simulation inputs and
speech, so keep them private. Default data directories and generated
`session_*/` folders are ignored by Git, including under custom output parents.
All references inside the journal are relative to its session directory.

Legacy transcripts remain readable through `resume_session()`. Compatible
legacy sessions retain their original prior-supply checks on first continuation;
recording starts at that point. Their earlier turns are included as baseline
history, but their original LLM requests cannot be recovered retroactively.

For Python callers, `SessionRecords.load(session_dir).replay()` is offline;
`.request(call)` expands a stored payload, and `.verify(factory)` re-runs inputs
with a `(model, role, provider) -> BaseAgent` factory. `Dyad(...,
sessions_dir=...).run(...)` records automatically. Custom agents should inherit
`BaseAgent`; those with additional request behavior should implement
`complete_request()` so the recorded payload is sent unchanged.

## Add a patient case

Copy `config/priors/patient/cases/_template.yaml` to `cases/<name>.yaml` and fill
in the five fields in the patient's own words. Leave symptoms out; the batch
runner adds them per condition. `uv run pytest tests/test_case_priors.py` checks
that a case contains no symptom vocabulary.

## Score sessions

```bash
uv run python evaluate_session_symptoms.py --sessions-dir data/sessions \
  --output-dir data/results/symptom_scores
```

Each patient turn that discusses a MADRS topic is rated by the MADRS-BERT
checkpoint (after translation to German, the language the rater expects), and
ratings are aggregated per session. Pin checkpoints with `--model-revision` and
`--translator-revision`; unpinned runs record the revision they resolved.

## Analyse a batch

`dyadic_sim/analysis/` compares injected conditions with controls within a
batch: a negation-aware symptom lexicon, an embedding measure, and checks that a
batch matches its declared design. Declare designs in `config/designs.yaml`
(start from `config/designs.example.yaml`). Each script documents its use under
`--help`.

Clinician rating packages for saved sessions are in `study_web/` (see its
README).

## Experiments

- `GRAPH_EXPERIMENT.md`: graph-first PHQ-9 round trip (process graph, intake
  profile, session voiced from the profile, reconstruction).
- `DIALOGUE_MADRS.md`: fine-tuning MADRS-BERT on patient-only dialogue.

## Tests

```bash
uv run pytest -q
uv run ruff check .
```

`uv run pytest --cov` adds a coverage table per file; `uv run coverage html`
then writes a browsable report to `htmlcov/`.
`tests/packaging/check_installed_wheel.sh` builds the wheel, installs it into a
fresh environment and uses it from outside the repository.

## License

BSD 3-Clause License: see `LICENSE`.

## AI Disclosure

AI tools (Claude, Codex) were used during development to audit code, fix bugs, and brainstorm possible implementations.
