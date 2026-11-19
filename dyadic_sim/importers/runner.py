"""Validate completely before publishing deterministic session directories."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dyadic_sim.core.external_sessions import EXTERNAL_SCHEMA, validate_external_session
from dyadic_sim.importers import ADAPTERS
from dyadic_sim.importers.common import (
    IMPORTER_VERSION,
    Adapter,
    DatasetError,
    SourceSession,
)


@dataclass
class ImportResult:
    sessions: list[tuple[dict, list[dict]]]
    summary: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _standardize(adapter: Adapter, source: SourceSession, fingerprint: str, index: int,
                 revision: str | None) -> tuple[dict, list[dict]]:
    # Hash only the derived/source key; neither raw IDs nor paths become filenames.
    session_id = adapter.name + "-" + hashlib.sha256(source.key.encode()).hexdigest()[:24]
    metadata = {
        "session_id": session_id, "source_kind": "external", "source_dataset": adapter.name,
        "source_session_id": source.source_id, "source_record_index": index,
        "identifier_basis": source.id_basis, "external_schema": EXTERNAL_SCHEMA,
        "importer_version": IMPORTER_VERSION, "source_format": adapter.source_format,
        "origin": adapter.origin, "conversation_language": "en", "patient_id": source.patient_id,
        "source_metadata": source.metadata,
        "provenance": {"url": adapter.url, "license": adapter.license, "sha256": fingerprint,
                       "revision": revision},
        # Explicit absence avoids interpreting an empty symptom dictionary as a
        # no-symptoms control. Source profiles remain under source_metadata.
        "patient_prior": None, "patient_symptom_levels": None, "patient_model": None,
        "therapist_model": None, "seed": None, "generation_parameters": None,
        "initial_patient_prompt": None, "turn_count": len(source.utterances),
    }
    rows = [
        {"turn": position, "speaker": item["speaker"],
         f"{item['speaker']}_text": item["text"], "utterance_id": item["id"],
         "annotations": item["annotations"]}
        for position, item in enumerate(source.utterances, 1)
    ]
    validate_external_session(metadata, rows)
    return metadata, rows


def import_dataset(dataset: str, input_path: str | Path, *, skip_invalid: bool = False,
                   source_revision: str | None = None) -> ImportResult:
    """Parse without writing; diagnostics contain locators and fixed messages only."""
    if dataset not in ADAPTERS:
        raise DatasetError("Unsupported dataset")
    adapter = ADAPTERS[dataset]
    path = Path(input_path)
    if path.is_dir():
        candidate = path / adapter.filename
        if dataset == "annomi" and not candidate.exists():
            candidate = path / "AnnoMI-simple.csv"
        path = candidate
    if not path.is_file():
        raise DatasetError(f"Missing source file; provide {adapter.filename} or its containing directory")
    fingerprint = _sha256(path)
    sessions, issues, seen = [], [], set()
    count = 0
    for index, record in adapter.records(path):
        count += 1
        try:
            source = adapter.convert(record, index)
            if source.key in seen:
                raise DatasetError("Duplicate session identifier")
            standardized = _standardize(adapter, source, fingerprint, index, source_revision)
            seen.add(source.key)
            sessions.append(standardized)
        except ValueError as exc:
            issues.append({"record": index, "reason": str(exc)})
    if count == 0:
        raise DatasetError("Dataset contains no session records")
    if _sha256(path) != fingerprint:
        raise DatasetError("Source file changed during import; retry with a stable copy")
    summary = {
        "source_dataset": dataset, "importer_version": IMPORTER_VERSION,
        "source_sha256": fingerprint, "source_revision": source_revision,
        "records_seen": count, "sessions_imported": len(sessions),
        "sessions_skipped": len(issues), "utterances_imported": sum(len(r) for _, r in sessions),
        "issues": issues, "valid": not issues, "skip_invalid": skip_invalid,
    }
    return ImportResult(sessions, summary)


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n"


def write_import(result: ImportResult, output_path: str | Path) -> None:
    """Publish a new directory atomically; an identical rerun is a safe no-op.

    A changed import must use another output directory, protecting prior imports
    and preventing stale sessions from surviving a smaller rerun.
    """
    if result.summary["issues"] and not result.summary["skip_invalid"]:
        raise DatasetError("Validation failed; no output written (use --skip-invalid to retain valid sessions)")
    if not result.sessions:
        raise DatasetError("No valid sessions to write")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".dataset-import-", dir=output.parent))
    try:
        for metadata, rows in result.sessions:
            validate_external_session(metadata, rows)
            directory = temporary / metadata["session_id"]
            directory.mkdir()
            (directory / "metadata.json").write_text(_json(metadata), encoding="utf-8")
            (directory / "transcript.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows),
                encoding="utf-8",
            )
        (temporary / "import_summary.json").write_text(_json(result.summary), encoding="utf-8")
        if output.exists():
            expected = {p.relative_to(temporary) for p in temporary.rglob("*") if p.is_file()}
            actual = {p.relative_to(output) for p in output.rglob("*") if p.is_file()}
            if expected != actual or any(
                (output / rel).is_symlink() or (temporary / rel).read_bytes() != (output / rel).read_bytes()
                for rel in expected
            ):
                raise DatasetError("Output already exists with different contents; choose a new output directory")
        else:
            temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
