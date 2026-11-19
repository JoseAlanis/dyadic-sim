# External therapy dataset importers

Import CACTUS, MAGneT, Graph2Counsel and AnnoMI into the existing
`metadata.json` / `transcript.jsonl` session layout. This feature starts from
`upstream/main` and has no dependency on the unmerged session-replay feature or
the rubric-judge feature. It does not make imported sessions resumable.

## Verified sources and access

The sources below were checked on 2026-11-19. All four conversation releases
were downloadable without authentication. Download them yourself under
`data/external/`, which is Git-ignored. The importer is local and never uploads,
redownloads, or redistributes source data. Retain the original notices and cite
the dataset publications when publishing results. Code-repository licenses and
dataset licenses can differ.

| Dataset | Publication and official sources | Supported file | Dataset license / access |
|---|---|---|---|
| CACTUS | [Lee et al., Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.832/), [repository](https://github.com/coding-groot/cactus), [release](https://huggingface.co/datasets/LangAGI-Lab/cactus) | `cactus.json`, JSON array | Dataset card says `gpl` without a version; repository specifies GPL-2.0. Preserve notices and resolve the release's precise terms before redistribution. |
| MAGneT | [Mandal et al., Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.282/), [repository](https://github.com/UKPLab/emnlp2026-magnet), [release](https://huggingface.co/datasets/UKPLab/MAGneT), [TUdatalib mirror](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5072) | `MAGneT_dataset.json`, JSON array | GPL-2.0 per dataset card; repository code is Apache-2.0. |
| Graph2Counsel | [Mandal et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.85/), [repository](https://github.com/UKPLab/emnlp2026-graph2counsel), [release](https://huggingface.co/datasets/UKPLab/Graph2Counsel), [TUdatalib mirror](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5071) | `graph2counsel_dataset.json`, JSON array | CC-BY-SA-4.0 per dataset card; repository code is Apache-2.0. Attribution and share-alike apply to redistribution/adaptations. |
| AnnoMI | [Wu et al., ICASSP 2022](https://doi.org/10.1109/ICASSP43922.2022.9746035), [extended 2023 paper](https://www.mdpi.com/1999-5903/15/3/110), [official repository and CSV downloads](https://github.com/uccollab/AnnoMI) | `AnnoMI-simple.csv` or `AnnoMI-full.csv` | The extended paper's Data Availability statement specifies Public Domain. The repository has no separate license file. Video rights are separate; no video is imported. |

CACTUS, MAGneT and Graph2Counsel contain **synthetic** counseling. AnnoMI
contains human-performed motivational-interviewing **demonstrations**, rather
than verified longitudinal clinical treatment records. Cross-dataset metrics
are descriptions of speech and model outputs, not equivalent clinical evidence.

Verification used these public release revisions:

| Source | Revision |
|---|---|
| CACTUS, Hugging Face | `237cb781cb6cbab609bc11f02a24ea6bc408ea4b` |
| MAGneT, Hugging Face | `56bca8fc16fb21cc4f6e4bca41a81036aca07280` |
| Graph2Counsel, Hugging Face | `8c0cbd3317f4cfb98dfcadafe92355a5106e2884` |
| AnnoMI, GitHub | `42936645ec3857a9c84ab296a36a3c34b779ef49` |

## Source mappings

### CACTUS

Each array record has a `dialogue` script with line-initial `Counselor:` and
`Client:` labels, mapped to `therapist` and `patient`. Label order determines
chronology. Multiline continuations stay in the same utterance. Unlabelled
preambles, unknown line-initial labels and empty speech reject the session;
ambiguous script content is never assigned a role by alternation.

`thought`, `patterns`, `intake_form`, `cbt_technique`, `cbt_plan`, `attitude`, the
original script, and any other record fields remain in `source_metadata`.
The original script retains formatting around parsed delimiters. There is no
released session or patient ID. A one-based record locator is explicitly marked
as derived; `source_session_id` and `patient_id` are null. Reordering or subsetting
the source changes locators; compare fingerprints before joining imports.

### MAGneT

Every array record's `dialogue` is an ordered list of `{role, message}` objects.
`counselor` maps to therapist and `client` to patient. Consecutive same-role
messages remain separate. `AI_client` (including intake, attitude and available
history), `AI_counselor` (including CBT/response information), and other top-level
fields remain in `source_metadata`. Additional message fields remain in the
utterance annotation object under `source_fields`, alongside the original speaker
label. Session IDs are derived from record position, with the same explicit limitations as CACTUS.
No stable patient linkage is inferred from profile text.

### Graph2Counsel

`dialog` contains ordered `{speaker, message}` objects, with `counselor` / `client`
role mapping. The composite `(patient, session, variation)` identifies each
synthetic conversation; all three integers are required. A variation is a distinct
conversation, not another annotation of the same transcript.

`cpg` (including process-relation edges), `profile`, `counselor_strategies`, the
three identifiers, and any other record metadata are preserved. Several source
sessions and synthetic variations can share a patient/CPG lineage. The released
`patient` value stays in `source_metadata`; it is not promoted to a verified
synthetic-person `patient_id`. Use the lineage for grouped splitting and account
for profile variations before statistical comparisons.

### AnnoMI

Both official CSVs are supported. Group by `transcript_id` and sort numerically
by `utterance_id`, never by file order, transcript ID or timestamp string.
`interlocutor=therapist` remains therapist; `client` becomes patient.
`mi_quality`, `video_title`, `video_url` and `topic` are session metadata.

The original `utterance_id` is retained. Timestamp, original interlocutor,
`main_therapist_behaviour`, `client_talk_type` and additional columns are retained
in an annotation list. Full-release fields include `annotator_id`,
`therapist_input_exists/subtype`, `reflection_exists/subtype`, and
`question_exists/subtype`. Literal `n/a`, empty values and string booleans are
preserved rather than converted into clinical absence. These are MI labels,
not symptom severities.

Full CSV rows sharing a transcript/utterance ID are grouped into **one** speech
utterance with every annotator's labels. Conflicting speech, roles, timestamps or
session metadata reject the session. Duplicate utterance/annotator IDs also
reject it; no annotator consensus is invented. Neither CSV supplies stable client
identities across demonstrations, so `patient_id` remains null.

## Output contract

An import destination contains `import_summary.json` and one directory per
session. Session directory names combine a dataset namespace with a digest of
the session key. Source IDs cannot create paths or collide across datasets.

Each session uses the native two-file layout:

- `metadata.json`: `session_id`, `source_kind="external"`, `source_dataset`,
  `origin` (`synthetic` or `human_demonstration`), `source_session_id`,
  `source_record_index`, `identifier_basis`, `source_metadata`,
  `external_schema="external-session-v1"`, `source_format`, `importer_version`,
  `conversation_language`, `turn_count`, and provenance containing the official
  URL, license notice, input SHA-256 and optional supplied revision.
- `transcript.jsonl`: one source utterance per row, containing one-based `turn`,
  `speaker`, `utterance_id`, `annotations`, and exactly one of `patient_text` or
  `therapist_text`. This sparse use of native text fields preserves chronology
  without merging speakers, fabricating replies or adding blank utterances.

`source_format` names the adapter's verified format contract; its suffix is not
an official dataset version. `--source-revision` can record the actual public
release version. The SHA-256 identifies the bytes actually read (including any
user-created subset), independently of the revision supplied by the caller.
Input paths, filenames, timestamps and environment details are not serialized.

Patient priors, injected symptom levels, patient/model IDs, seeds, and generation
parameters remain explicitly null when unavailable. Source-provided profile
material is preserved under `source_metadata`, never translated into dyadic-sim
injection labels. The import summary records valid and skipped session counts,
utterance count, fingerprint and fixed error messages with record locators.

## Commands

Use a release file or a directory containing the expected filename. A directory
with both AnnoMI releases selects full; select the simple file explicitly when
needed. JSON must be an array, not a chat-format export, JSONL or a notebook's
intermediate data. GitHub evaluation inputs are not substitutes for the released
CACTUS or MAGneT conversation datasets.

```bash
uv run dyadic-sim import-dataset --dataset cactus \
  --input data/external/raw/cactus.json --output data/external/converted/cactus
uv run dyadic-sim import-dataset --dataset magnet \
  --input data/external/raw/MAGneT_dataset.json --output data/external/converted/magnet
uv run dyadic-sim import-dataset --dataset graph2counsel \
  --input data/external/raw/graph2counsel_dataset.json --output data/external/converted/graph2counsel
uv run dyadic-sim import-dataset --dataset annomi \
  --input data/external/raw/AnnoMI-full.csv --output data/external/converted/annomi

# Inspect without writing. The exit code is nonzero on validation failures.
uv run dyadic-sim import-dataset --dataset annomi \
  --input data/external/raw/AnnoMI-simple.csv --validate-only

# Explicitly permit partial imports; every skipped session appears in the summary.
uv run dyadic-sim import-dataset --dataset cactus \
  --input data/external/raw/cactus.json --output data/external/converted/cactus-reviewed \
  --skip-invalid
```

Strict validation is the default: no output is written if any session is invalid.
A file-level parse failure always stops the import, since boundaries may be
unrecoverable. Missing files, wrong formats, empty datasets, missing text or
roles, duplicate identifiers and nonfinite JSON values are errors. Unknown
speakers reject the entire affected session, never just the utterance. A session
must contain both roles; having both does not assert clinical completeness.

An identical rerun is a no-op. A changed import requires a new destination;
existing files are never overwritten or mixed with stale sessions. JSON files
and CSV session groups are currently parsed in memory. Add an adapter module and
register its `Adapter` in `importers/__init__.py` to support another dataset;
existing adapters need no changes.

## Analysis and assessment

```bash
# Apply the same descriptive metrics to imported and generated corpora.
uv run dyadic-sim analyze-transcripts --sessions-dir data/external/converted/magnet \
  --output data/results/external/magnet-transcripts.json
uv run dyadic-sim analyze-transcripts --sessions-dir data/sessions \
  --output data/results/generated-transcripts.json

# Optional model-based assessment using the existing instrument pipeline.
uv run dyadic-sim evaluate-session-symptoms --sessions-dir data/external/converted/magnet \
  --output-dir data/results/external/magnet-madrs
```

`analyze-transcripts` reports per-role utterance/word counts, mean words per
utterance, distinct-1/2 ratios, exact repetition and annotation-only utterances.
Tokenization uses Unicode word tokens with internal apostrophes and case folding;
bigrams never cross utterance boundaries, undefined ratios are null. These form
and diversity summaries are new shared helpers because upstream has no dedicated
form/diversity metric interface. Text is verbatim; generation cleaning is not
implicitly applied.

The command also reuses the existing PHQ-9/MADRS negation-aware expression lexicon
and its confirmation logic. Results contain counts and flags, not transcript
quotes or clinical scores. It includes direct patient evidence even without a
therapist opener. Model-based scoring separately excludes contextless patient
turns; it uses the nearest preceding therapist utterance for each patient turn,
never a generated fallback opener. Consecutive therapist utterances remain
available in the transcript, though the pair-based instrument uses only the
nearest one. Legitimate external repetitions are not removed as generation echo
artifacts.

Existing `patient_turns`, `patient_text`, `text_units` (including bounded embedding
units), and clinician snapshot builders recognize imported sessions. Expression
scoring preserves source labels in JSON and CSV and sets `prior_comparison` to
null for external sessions. Its model, translation and relevance logic are
unchanged. Model outputs remain research proxy estimates, not patient ground
truth. The optional assessment command downloads models as usual; no model
assessment is run by the importer.

Synthetic batch commands (`naive-prevalence`, `symptom-embed`, dose-response,
injection lift, control contrasts, and design checks) still require generated
case/condition metadata. Imported sessions deliberately have no fabricated
`case_name` and are not enrolled into these batch designs. Use
`analyze-transcripts` for source-labelled corpus descriptions, or call the text
unit helpers for a separately specified embedding comparison. The rubric judge
is not in this upstream base and is not copied from its feature branch.

## Validation and remaining comparison work

Tracked tests use only fictional fixtures shaped like the official releases.
They cover all adapters, speaker/order/boundary mapping, annotation disagreement,
malformed and empty input, duplicate IDs, validation, deterministic serialization,
output protection, CLI diagnostics and existing analysis/scoring integration.
Model integration tests use stubs and download no checkpoints.

```bash
uv run pytest -q
uv run ruff check .
```

Actual-source schema validation passed for 442 MAGneT sessions (18,564 utterances),
760 Graph2Counsel sessions (30,492 utterances), and both AnnoMI releases (133
sessions and 9,699 unique utterances each; full has 13,551 annotation rows).
A first-record CACTUS sample passed with 26 utterances; the full CACTUS release
has not been validated. Small actual-source subsets also undergo serialization
and transcript-analysis smoke checks. Downloaded data and derived outputs remain
Git-ignored and are not test fixtures.

No dataset was inaccessible. Unverified alternate releases and ambiguous CACTUS
script variants are unsupported and reported. Importing is complete for the
verified formats; before substantive comparisons, validate the intended full
releases, choose comparable dialogue lengths and topics, account for shared
profiles/CPG lineages, define sampling and aggregation, and pre-specify any model
or embedding instrument. MI labels and psychological graphs require a separate,
explicit evaluation design; they are not interchangeable symptom ground truth.
