"""Serialization, existing analysis/scoring and portable command integration."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from dyadic_sim.analysis.dialogue_metrics import analyze_session, form_metrics
from dyadic_sim.analysis.sessions import patient_text, patient_turns, text_units
from dyadic_sim.cli.analyze_transcripts import main as analyze_cli
from dyadic_sim.cli.import_dataset import main as import_cli
from dyadic_sim.core.external_sessions import validate_external_session
from dyadic_sim.importers.common import DatasetError
from dyadic_sim.importers.runner import import_dataset, write_import
from dyadic_sim.scoring.result_writer import write_directory_summary, write_turn_csv
from dyadic_sim.scoring.transcript_parser import (
    build_turn_pairs,
    load_prior_levels,
    load_session_source,
)
from dyadic_sim.study_web.snapshot import dialogue


def imported(tmp_path, source_records, write_source, dataset="magnet"):
    result = import_dataset(dataset, write_source(dataset, source_records[dataset]))
    output = tmp_path / "converted"
    write_import(result, output)
    return output / result.sessions[0][0]["session_id"], result


@pytest.mark.parametrize("dataset", ("cactus", "magnet", "graph2counsel", "annomi"))
def test_native_roundtrip(dataset, tmp_path, source_records, write_source):
    directory, result = imported(tmp_path, source_records, write_source, dataset)
    loaded = load_session_source(directory)
    assert loaded.metadata == result.sessions[0][0]
    assert loaded.transcript == result.sessions[0][1]
    validate_external_session(loaded.metadata, loaded.transcript)
    assert load_prior_levels(loaded.metadata) == ({}, "unavailable_external")
    assert patient_turns(str(directory))
    assert text_units(str(directory), unit="turn") == patient_turns(str(directory))
    assert patient_text(str(directory))
    shown, sources, notes = dialogue(loaded.metadata, loaded.transcript)
    assert len(shown) == len(loaded.transcript) == len(sources)
    assert [u["speaker"] for u in shown] == [r["speaker"] for r in loaded.transcript]
    assert not notes["empty_utterances"]
    analysis = analyze_session(directory)
    assert analysis["source_dataset"] == dataset
    assert analysis["utterances"] == len(loaded.transcript)
    assert "injection_lift" not in analysis


def test_real_repetitions_and_consecutive_patient_context(tmp_path, source_records, write_source):
    record = source_records["magnet"][0]
    record["dialogue"][0]["message"] = record["dialogue"][1]["message"]
    directory, _ = imported(tmp_path, source_records, write_source)
    pairs = build_turn_pairs(load_session_source(directory))
    assert len(pairs) == 2 and all(pair.valid for pair in pairs)
    assert pairs[0].patient_text == pairs[0].therapist_text
    assert pairs[1].therapist_text == pairs[0].therapist_text
    assert len(patient_turns(str(directory))) == 2


def test_patient_first_never_fabricates_context(tmp_path, source_records, write_source):
    record = source_records["magnet"][0]
    record["dialogue"] = [record["dialogue"][1], record["dialogue"][0]]
    record["dialogue"][0]["message"] = "I can't sleep."
    directory, _ = imported(tmp_path, source_records, write_source)
    pair, = build_turn_pairs(load_session_source(directory))
    assert not pair.valid and not pair.context_synthesized and pair.therapist_text == ""
    result = analyze_session(directory)
    assert result["assessment_pairs_without_context"] == 1
    assert result["lexicon_expression"]["phq9"]["sleep_problems"]["detected"]


@pytest.mark.parametrize("mutate", [
    lambda m, r: m.update(external_schema="unsupported"),
    lambda m, r: m.update(session_id="../unsafe"),
    lambda m, r: m["provenance"].update(sha256="invalid"),
    lambda m, r: m.pop("source_session_id"),
    lambda m, r: m.pop("source_dataset"),
    lambda m, r: r[1].update(utterance_id=r[0]["utterance_id"]),
    lambda m, r: r[0].update(turn=2),
    lambda m, r: r[0].update(turn=True),
    lambda m, r: r[0].update(speaker="observer"),
    lambda m, r: r[0].update(speaker=[]),
    lambda m, r: r[0].update(patient_text="Conflicting speech"),
    lambda m, r: r[0].update(therapist_text=""),
    lambda m, r: r[0].update(annotations={}),
    lambda m, r: r[0].update(annotations=["bad"]),
    lambda m, r: r[0].update(annotations=[{"value": float("nan")}]),
    lambda m, r: r.clear(),
])
def test_standardized_validation(mutate, source_records, write_source):
    meta, rows = copy.deepcopy(import_dataset("magnet", write_source("magnet", source_records["magnet"])).sessions[0])
    mutate(meta, rows)
    with pytest.raises(ValueError):
        validate_external_session(meta, rows)


def test_identical_rerun_and_existing_output_protected(tmp_path, source_records, write_source):
    directory, result = imported(tmp_path, source_records, write_source)
    output = directory.parent
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    write_import(result, output)
    assert before == {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    changed = copy.deepcopy(result)
    changed.sessions[0][1][0]["therapist_text"] = "A changed fictional line."
    with pytest.raises(DatasetError, match="already exists"):
        write_import(changed, output)
    assert before == {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert not list(tmp_path.glob(".dataset-import-*"))


def test_strict_validation_and_explicit_skip(tmp_path, source_records, write_source, capsys):
    records = source_records["magnet"] + [{"dialogue": []}]
    path = write_source("magnet", records)
    output = tmp_path / "out"
    args = ["--dataset", "magnet", "--input", str(path), "--output", str(output)]
    assert import_cli(args) == 1 and not output.exists()
    assert import_cli([*args, "--skip-invalid"]) == 0
    summary = json.loads((output / "import_summary.json").read_text())
    assert summary["sessions_imported"] == 1 and summary["sessions_skipped"] == 1
    assert str(tmp_path) not in capsys.readouterr().out


def test_validate_only_missing_file_and_invalid_json_privacy(tmp_path, source_records, write_source, capsys):
    path = write_source("magnet", source_records["magnet"])
    assert import_cli(["--dataset", "magnet", "--input", str(path), "--validate-only"]) == 0
    assert import_cli(["--dataset", "magnet", "--input", str(tmp_path / "missing"), "--validate-only"]) == 1
    path.write_text('[{"private-transcript-sentinel": broken}]')
    assert import_cli(["--dataset", "magnet", "--input", str(path), "--validate-only"]) == 1
    captured = capsys.readouterr()
    assert "private-transcript-sentinel" not in captured.err
    assert str(tmp_path) not in captured.err


def test_analysis_command_and_generated_comparison(tmp_path, source_records, write_source):
    directory, _ = imported(tmp_path, source_records, write_source)
    output = tmp_path / "metrics.json"
    assert analyze_cli(["--sessions-dir", str(directory.parent), "--output", str(output)]) == 0
    payload = json.loads(output.read_text())
    assert payload["sessions"][0]["source_dataset"] == "magnet"
    assert payload["synthetic_only_metrics"] == "not_calculated"
    generated = tmp_path / "generated"
    generated.mkdir()
    (generated / "metadata.json").write_text(json.dumps({"session_id": "fictional", "initial_patient_prompt": "Hello."}))
    (generated / "transcript.jsonl").write_text(json.dumps({"turn": 1, "patient_text": "Hello again.", "therapist_text": "Welcome."}))
    result = analyze_session(generated)
    assert result["source_dataset"] == "dyadic-sim" and result["utterances"] == 3
    assert result["by_role"]["patient"]["words"] == 2


def test_metric_definitions_do_not_cross_utterance_boundaries():
    metrics = form_metrics(["kite kite", "kite kite"])
    assert metrics["words"] == 4
    assert metrics["distinct_1"] == 0.25 and metrics["distinct_2"] == 0.5
    assert metrics["exact_repeat_fraction"] == 0.5
    assert form_metrics([])["distinct_1"] is None


def test_external_scoring_uses_existing_instrument_without_prior_comparison(tmp_path, source_records, write_source, monkeypatch):
    # No model downloads: exercise actual pipeline composition with a stub scorer.
    from dyadic_sim.scoring.config import ScoringConfig
    from dyadic_sim.scoring.pipeline import SymptomScoringPipeline

    directory, _ = imported(tmp_path, source_records, write_source)
    pipeline = object.__new__(SymptomScoringPipeline)
    pipeline.config = ScoringConfig()
    pipeline.instrument = pipeline.config.instrument
    from types import SimpleNamespace
    pipeline.translator = SimpleNamespace(model_id="fictional-translator")
    pipeline.regressor = SimpleNamespace(device="cpu", batch_size=1)
    pipeline.turn_scorer = SimpleNamespace(score_session=lambda pairs: [])
    monkeypatch.setattr("dyadic_sim.scoring.pipeline.compare_prior_expression_prediction",
                        lambda *args: pytest.fail("External sessions must not compare injection priors"))
    result = pipeline.score_session(directory)
    assert result["source_dataset"] == "magnet"
    assert result["prior_comparison"] is None and result["source_path"] is None
    assert all(value["raw_session_score"] is None for value in result["topics"].values())
    summary = tmp_path / "scores.csv"
    write_directory_summary([result], summary)
    assert next(csv.DictReader(summary.open()))["source_dataset"] == "magnet"
    turn_csv = tmp_path / "turns.csv"
    result["turn_results"] = [{"turn_index": 2}]
    write_turn_csv(result, turn_csv)
    assert next(csv.DictReader(turn_csv.open()))["source_dataset"] == "magnet"


def test_dataset_namespace_and_safe_filenames(tmp_path, source_records, write_source):
    results = [import_dataset(dataset, write_source(dataset, source_records[dataset])) for dataset in ("cactus", "magnet")]
    assert results[0].sessions[0][0]["session_id"] != results[1].sessions[0][0]["session_id"]
    for row in source_records["annomi"]:
        row["transcript_id"] = "../fictional/id"
    result = import_dataset("annomi", write_source("annomi", source_records["annomi"]))
    write_import(result, tmp_path / "safe")
    assert Path(result.sessions[0][0]["session_id"]).name == result.sessions[0][0]["session_id"]
