"""Validation of external sessions stored in the existing two-file format.

Each external transcript row holds exactly one utterance. Sparse patient_text /
therapist_text fields preserve consecutive speakers without merging their speech.
"""

from __future__ import annotations

import json
import re
from typing import Any

EXTERNAL_SCHEMA = "external-session-v1"


def validate_external_session(metadata: dict, rows: list[dict]) -> None:
    """Reject ambiguous roles, missing text, duplicate IDs and invalid ordering."""
    if not isinstance(metadata, dict) or not isinstance(rows, list):
        raise ValueError("Expected metadata object and transcript list")  # noqa: TRY004
    if metadata.get("source_kind") != "external" or metadata.get("external_schema") != EXTERNAL_SCHEMA:
        raise ValueError("Unsupported external session schema")
    for key in ("session_id", "source_dataset", "importer_version", "source_format", "origin"):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            raise ValueError(f"Missing external metadata field: {key}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", metadata["session_id"]):
        raise ValueError("Unsafe session identifier")
    if not isinstance(metadata.get("source_metadata"), dict):
        raise ValueError("source_metadata must be an object")  # noqa: TRY004
    provenance = metadata.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("sha256"), str):
        raise ValueError("Missing source fingerprint")  # noqa: TRY004
    if not re.fullmatch(r"[a-f0-9]{64}", provenance["sha256"]):
        raise ValueError("Invalid source fingerprint")
    if "source_session_id" not in metadata or (
        metadata["source_session_id"] is not None and not isinstance(metadata["source_session_id"], str)
    ):
        raise ValueError("source_session_id must be a string or null")
    if not rows:
        raise ValueError("Session has no utterances")
    seen: set[str] = set()
    roles = set()
    for position, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError("Utterance must be an object")  # noqa: TRY004
        speaker = row.get("speaker")
        if not isinstance(speaker, str) or speaker not in {"therapist", "patient"}:
            raise ValueError("Unsupported speaker label")
        roles.add(speaker)
        text = row.get(f"{speaker}_text")
        other = "patient" if speaker == "therapist" else "therapist"
        if not isinstance(text, str) or not text.strip() or row.get(f"{other}_text") is not None:
            raise ValueError("Utterance must contain exactly one nonempty speaker text")
        if type(row.get("turn")) is not int or row["turn"] != position:
            raise ValueError("Utterance positions must be consecutive and ordered")
        uid = row.get("utterance_id")
        if not isinstance(uid, str) or not uid or uid in seen:
            raise ValueError("Missing or duplicate utterance identifier")
        seen.add(uid)
        if not isinstance(row.get("annotations"), list) or any(
            not isinstance(item, dict) for item in row["annotations"]
        ):
            raise ValueError("Utterance annotations must be a list of objects")
    if roles != {"therapist", "patient"}:
        raise ValueError("Session must contain both therapist and patient speech")
    # This also rejects NaN and non-JSON annotation values before serialization.
    try:
        json.dumps([metadata, rows], allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Session contains non-JSON values") from exc


def external_utterances(metadata: dict, rows: list[dict]) -> list[dict[str, Any]]:
    """A common ordered view for analysis, scoring and clinician snapshots."""
    validate_external_session(metadata, rows)
    return [
        {"speaker": row["speaker"], "turn": row["turn"],
         "text": row[f"{row['speaker']}_text"], "utterance_id": row["utterance_id"],
         "annotations": row["annotations"]}
        for row in rows
    ]
