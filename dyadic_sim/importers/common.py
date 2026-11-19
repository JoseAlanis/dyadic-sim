"""Shared adapter contract, source readers, role mapping and safe diagnostics."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IMPORTER_VERSION = "1.0"


class DatasetError(ValueError):
    """A source-format error whose message contains no source text or paths."""


@dataclass
class SourceSession:
    key: str
    source_id: str | None
    utterances: list[dict]
    metadata: dict = field(default_factory=dict)
    patient_id: str | None = None
    id_basis: str = "source_identifier"


@dataclass(frozen=True)
class Adapter:
    name: str
    filename: str
    source_format: str
    url: str
    license: str
    origin: str
    records: Callable[[Path], Iterable[tuple[int, Any]]]
    convert: Callable[[Any, int], SourceSession]


def json_records(path: Path) -> Iterable[tuple[int, Any]]:
    """The three published synthetic releases are JSON arrays of sessions."""
    if path.suffix.lower() != ".json":
        raise DatasetError("Expected a JSON array release (.json)")
    try:
        with path.open(encoding="utf-8-sig") as handle:
            data = json.load(handle, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise DatasetError("Invalid JSON source") from exc
    if not isinstance(data, list):
        raise DatasetError("Expected a top-level JSON array of sessions")
    yield from enumerate(data, 1)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise DatasetError("Duplicate JSON object field in source")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise DatasetError("Nonfinite JSON number in source")


def require_object(value: Any) -> dict:
    if not isinstance(value, dict):
        raise DatasetError("Session must be an object")
    return value


def require_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError("Missing or empty utterance text")
    return value


def role(value: Any, mapping: dict[str, str]) -> str:
    if not isinstance(value, str) or value.strip().casefold() not in mapping:
        raise DatasetError("Unsupported speaker label")
    return mapping[value.strip().casefold()]


def utterance(speaker: str, text: str, uid: str, annotations: list[dict] | None = None) -> dict:
    return {"speaker": speaker, "text": require_text(text), "id": uid,
            "annotations": annotations if annotations is not None else []}


def message_list(value: Any, speaker_key: str) -> list[dict]:
    """List order is authoritative; no alternation or positional roles assumed."""
    if not isinstance(value, list) or not value:
        raise DatasetError("Missing or empty dialogue list")
    output = []
    for index, item in enumerate(value, 1):
        item = require_object(item)
        speaker = role(item.get(speaker_key), {"counselor": "therapist", "client": "patient"})
        source_fields = {k: v for k, v in item.items() if k != "message"}
        # Nest source fields so an additional source key cannot overwrite our
        # original-role marker or any other source annotation.
        output.append(utterance(speaker, item.get("message"), str(index),
                                [{"source_speaker": item[speaker_key], "source_fields": source_fields}]))
    return output
