"""Adapter contracts: ordering, grouping, annotations and rejected sessions."""

from __future__ import annotations

import copy

import pytest

from dyadic_sim.importers.common import DatasetError
from dyadic_sim.importers.runner import import_dataset, write_import

DATASETS = ("cactus", "magnet", "graph2counsel", "annomi")


@pytest.mark.parametrize("dataset", DATASETS)
def test_roles_order_and_provenance(dataset, source_records, write_source):
    result = import_dataset(dataset, write_source(dataset, source_records[dataset]), source_revision="public-revision")
    assert result.summary["valid"]
    metadata, rows = result.sessions[0]
    assert rows[0]["speaker"] == "therapist"
    assert rows[1]["speaker"] == "patient"
    assert [row["turn"] for row in rows] == list(range(1, len(rows) + 1))
    assert metadata["source_dataset"] == dataset
    assert metadata["source_kind"] == "external"
    assert metadata["provenance"]["revision"] == "public-revision"
    assert len(metadata["provenance"]["sha256"]) == 64
    assert metadata["patient_symptom_levels"] is None
    assert metadata["patient_prior"] is None
    assert metadata["patient_model"] is None
    assert metadata["patient_id"] is None
    assert "case_name" not in metadata and "generation_version" not in metadata


def test_cactus_multiline_and_source_metadata(source_records, write_source):
    meta, rows = import_dataset("cactus", write_source("cactus", source_records["cactus"])).sessions[0]
    assert rows[1]["patient_text"] == "It fell.\nI can try again."
    assert rows[0]["annotations"] == [{"source_speaker": "Counselor"}]
    assert meta["source_metadata"] == source_records["cactus"][0]
    assert meta["source_session_id"] is None
    assert meta["identifier_basis"] == "one_based_record_index"


def test_magnet_keeps_consecutive_speakers_and_nested_metadata(source_records, write_source):
    record = source_records["magnet"][0]
    record["dialogue"][1]["released_extra"] = {"label": "fictional"}
    meta, rows = import_dataset("magnet", write_source("magnet", [record])).sessions[0]
    assert [r["speaker"] for r in rows] == ["therapist", "patient", "patient", "therapist"]
    assert meta["source_metadata"]["AI_client"] == record["AI_client"]
    assert meta["source_metadata"]["AI_counselor"] == record["AI_counselor"]
    assert rows[1]["annotations"][0]["source_fields"]["released_extra"] == {"label": "fictional"}


def test_graph_composite_ids_and_cpg_lineage(source_records, write_source):
    first = source_records["graph2counsel"][0]
    variants = [first, {**first, "variation": 1}, {**first, "session": 3}, {**first, "patient": 2}]
    result = import_dataset("graph2counsel", write_source("graph2counsel", variants))
    assert len({meta["session_id"] for meta, _ in result.sessions}) == 4
    assert result.sessions[0][0]["source_session_id"] == "patient-1-session-2-variation-0"
    assert result.sessions[0][0]["source_metadata"]["cpg"] == first["cpg"]
    assert result.sessions[0][0]["patient_id"] is None  # lineage is not a verified person


def test_annomi_numeric_sort_boundaries_and_full_annotations(source_records, write_source):
    rows = source_records["annomi"]
    full = [{**row, "annotator_id": "0", "reflection_exists": "False"} for row in rows]
    full += [{**full[0], "annotator_id": "1", "client_talk_type": "neutral"}]
    full += [{**row, "transcript_id": "9"} for row in full[:2]]
    result = import_dataset("annomi", write_source("annomi", full))
    assert len(result.sessions) == 2
    meta, turns = result.sessions[0]
    assert meta["source_session_id"] == "2" and meta["source_metadata"]["release"] == "full"
    assert [t["utterance_id"] for t in turns] == ["2", "10"]
    assert len(turns[1]["annotations"]) == 2
    assert {a["client_talk_type"] for a in turns[1]["annotations"]} == {"change", "neutral"}
    assert turns[1]["annotations"][0]["timestamp"] == "00:00:10"


@pytest.mark.parametrize("dataset", DATASETS)
def test_empty_dataset(dataset, write_source):
    with pytest.raises(DatasetError, match="no session"):
        import_dataset(dataset, write_source(dataset, []))


@pytest.mark.parametrize("dataset", DATASETS)
def test_unexpected_speaker_rejects_whole_session(dataset, source_records, write_source, tmp_path):
    records = source_records[dataset]
    if dataset == "cactus":
        records[0]["dialogue"] = "Counselor: Hello.\nObserver: Unrecognized speaker.\nClient: Hello."
    elif dataset == "annomi":
        records[0]["interlocutor"] = "observer"
    elif dataset == "magnet":
        records[0]["dialogue"][1]["role"] = "observer"
    else:
        records[0]["dialog"][1]["speaker"] = "observer"
    result = import_dataset(dataset, write_source(dataset, records))
    assert result.summary["sessions_skipped"] == 1
    assert not result.sessions
    with pytest.raises(DatasetError, match="Validation failed"):
        write_import(result, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("dataset", DATASETS)
def test_missing_text(dataset, source_records, write_source):
    records = source_records[dataset]
    if dataset == "cactus":
        records[0].pop("dialogue")
    elif dataset == "annomi":
        records[0]["utterance_text"] = ""
    elif dataset == "magnet":
        records[0]["dialogue"][1].pop("message")
    else:
        records[0]["dialog"][1]["message"] = None
    result = import_dataset(dataset, write_source(dataset, records))
    assert result.summary["sessions_skipped"] == 1


@pytest.mark.parametrize("dataset", ("graph2counsel", "annomi"))
def test_duplicate_identifiers(dataset, source_records, write_source):
    records = source_records[dataset]
    records.append(copy.deepcopy(records[0]))
    result = import_dataset(dataset, write_source(dataset, records))
    assert not result.summary["valid"]
    assert "Duplicate" in result.summary["issues"][0]["reason"]


@pytest.mark.parametrize("field", ("utterance_text", "interlocutor", "timestamp", "topic"))
def test_annomi_conflicting_annotations_reject_session(field, source_records, write_source):
    rows = [{**row, "annotator_id": "0"} for row in source_records["annomi"]]
    rows.append({**rows[0], "annotator_id": "1", field: "conflict"})
    assert not import_dataset("annomi", write_source("annomi", rows)).summary["valid"]


@pytest.mark.parametrize("value", (None, True, "1", -1))
def test_graph_requires_published_identifier_types(value, source_records, write_source):
    source_records["graph2counsel"][0]["patient"] = value
    assert not import_dataset("graph2counsel", write_source("graph2counsel", source_records["graph2counsel"])).summary["valid"]


def test_missing_files_and_unsupported_formats(tmp_path):
    with pytest.raises(DatasetError, match="Missing source"):
        import_dataset("cactus", tmp_path)
    bad = tmp_path / "data.csv"
    bad.write_text("fictional")
    with pytest.raises(DatasetError, match="Expected a JSON"):
        import_dataset("magnet", bad)


@pytest.mark.parametrize("content", ('{}', '[', '[NaN]'))
def test_invalid_json_containers(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content)
    with pytest.raises(DatasetError):
        import_dataset("cactus", path)


def test_missing_csv_columns_and_session_boundary(tmp_path, source_records, write_source):
    path = tmp_path / "bad.csv"
    path.write_text("utterance_id\n1\n")
    with pytest.raises(DatasetError, match="columns"):
        import_dataset("annomi", path)
    source_records["annomi"][0]["transcript_id"] = ""
    with pytest.raises(DatasetError, match="boundary"):
        import_dataset("annomi", write_source("annomi", source_records["annomi"]))


def test_duplicate_json_fields_are_not_silently_overwritten(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('[{"dialogue": [], "dialogue": []}]')
    with pytest.raises(DatasetError, match="Duplicate JSON"):
        import_dataset("magnet", path)


@pytest.mark.parametrize("dataset", ("cactus", "magnet", "graph2counsel"))
def test_missing_one_role_rejects_incomplete_dialogue(dataset, source_records, write_source):
    record = source_records[dataset][0]
    if dataset == "cactus":
        record["dialogue"] = "Client: A fictional line."
    elif dataset == "magnet":
        record["dialogue"] = [record["dialogue"][0]]
    else:
        record["dialog"] = [record["dialog"][0]]
    result = import_dataset(dataset, write_source(dataset, [record]))
    assert result.summary["sessions_skipped"] == 1
    assert "both therapist and patient" in result.summary["issues"][0]["reason"]


def test_annomi_malformed_csv_row_is_reported(tmp_path, source_records, write_source):
    path = write_source("annomi", source_records["annomi"])
    with path.open("a") as handle:
        handle.write("2,high\n")
    result = import_dataset("annomi", path)
    assert result.summary["sessions_skipped"] == 1
    assert "number of fields" in result.summary["issues"][0]["reason"]


def test_repeated_parse_is_deterministic(source_records, write_source):
    path = write_source("magnet", source_records["magnet"])
    assert import_dataset("magnet", path) == import_dataset("magnet", path)


def test_input_directory_uses_official_release_name(tmp_path, source_records, write_source):
    write_source("magnet", source_records["magnet"], "MAGneT_dataset.json")
    assert import_dataset("magnet", tmp_path).summary["sessions_imported"] == 1
    write_source("annomi", source_records["annomi"], "AnnoMI-simple.csv")
    assert import_dataset("annomi", tmp_path).summary["sessions_imported"] == 1


@pytest.mark.parametrize("label", ("Observer:hello", "  Observer: hello"))
def test_cactus_unknown_labels_are_not_absorbed_as_speech(label, source_records, write_source):
    record = source_records["cactus"][0]
    record["dialogue"] = "Counselor: Hello.\n" + label + "\nClient: Hello."
    result = import_dataset("cactus", write_source("cactus", [record]))
    assert result.summary["sessions_skipped"] == 1


def test_source_annotation_cannot_overwrite_role_provenance(source_records, write_source):
    record = source_records["magnet"][0]
    record["dialogue"][0]["source_speaker"] = "fictional-source-annotation"
    _meta, rows = import_dataset("magnet", write_source("magnet", [record])).sessions[0]
    annotation = rows[0]["annotations"][0]
    assert annotation["source_speaker"] == "counselor"
    assert annotation["source_fields"]["source_speaker"] == "fictional-source-annotation"
