# V6 assessor comparisons

These scripts reproduce the December 2026 pilot report and the separate
replication figures. They expect the original local study folders under
`data/`. Transcripts, API responses, results and credentials stay outside Git.
Run the commands from the repository root with the project environment
installed. Keep Python assertions enabled for the study checks.

## Pilot with 30 conversations

The report compares Qwen2.5 14B with DeepSeek V4.1 Flash on the same Mistral
Nemo transcripts, then compares Mistral Nemo, Qwen 3.5 and Llama 3.1 patients
using DeepSeek. Each pairing has nine single-symptom sessions and a control.
Mistral Nemo plays the therapist for Mistral and Qwen. Llama plays both roles.

The archived inputs are the Mistral pilot in `data/mistral_v6_1T7Te0OL`, the
Qwen pilot in `data/saia_patient_v6_PzpsJyfJ` and the Llama transcripts in
`data/assessor_v6_wdO3kRWV`. Extraction checks the original Mistral and Qwen
rubric JSON files and ratings tables against the session metadata. It checks
the replication index to exclude overlapping sessions. The default output
folder is `data/results/v6-assessor-comparison`. Set `V6_PILOT_OUT` to change it.

```bash
export PYTHONPATH="$PWD"
pilot=scripts/v6_assessor/pilot
.venv/bin/python "$pilot/rate.py" --check
.venv/bin/python "$pilot/rate.py" --offline
.venv/bin/python "$pilot/extract.py"
```

The check validates the Llama pilot against the Mistral pilot without
contacting a service. Offline scoring reuses session results in `llama/`
or saved item responses in `cache/` under the output folder. Skip that step
if the ten Llama score files already exist.

Only `rate.py --score` sends synthetic conversation text to GWDG SAIA.
It prompts for a key or reads `SAIA_API_KEY` from the process environment.
It sends up to 210 initial item requests for the Llama pilot plus any retries.
It reuses completed items and stops on quota exhaustion. The service must
offer the same DeepSeek model used by the archived pilots.

The report needs python-docx, Pillow, pypdf, LibreOffice, Lato, Liberation
Sans Narrow and Times New Roman. The captions and checks describe this
specific study. Review the counts and text before using different inputs.

```bash
out=${V6_PILOT_OUT:-data/results/v6-assessor-comparison}
uv run --with python-docx --with pillow python "$pilot/report.py"
soffice --headless --convert-to pdf --outdir "$out" "$out/v6-assessor-report.docx"
uv run --with python-docx --with pypdf python "$pilot/validate.py"
```

## Separate replication analysis with 540 conversations

These figures use the project symptom lexicons, local MiniLM embeddings and
existing realism measures. They do not assign DeepSeek ratings to the 540
sessions. The final figure presents the earlier pilot separately.

The inputs are the verified `data/v6_replications` index and sessions,
`data/results/realism-replications-20261218/scored_sessions.csv` and the
Qwen pilot's `saia/paired.csv`. The MiniLM revision in `measure.py` must be
in the local Hugging Face cache. Generation and realism scoring scripts are
on the `codex/v6-realism` branch. Set `V6_REPLICATION_OUT` to change the
default output directory of `data/results/v6-symptoms-20261218`.

```bash
export PYTHONPATH="$PWD"
rep=scripts/v6_assessor/replications
.venv/bin/python "$rep/measure.py"
.venv/bin/python "$rep/plot.py"
.venv/bin/python "$rep/package.py"
```

To redraw from saved measures, start with the plotting step. The viewer
and ZIP contain excerpts from synthetic conversations. Keep them with the
study data. The ZIP includes the analysis scripts and tables.
