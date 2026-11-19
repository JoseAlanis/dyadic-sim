"""AnnoMI simple/full CSV; repeated full rows annotate the same utterance."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from dyadic_sim.importers.common import (
    Adapter,
    DatasetError,
    SourceSession,
    role,
    utterance,
)

SESSION_FIELDS = ("transcript_id", "mi_quality", "video_title", "video_url", "topic")
TURN_FIELDS = ("utterance_id", "interlocutor", "timestamp", "utterance_text")
REQUIRED = {*SESSION_FIELDS, *TURN_FIELDS, "main_therapist_behaviour", "client_talk_type"}


def records(path: Path) -> Iterable[tuple[int, Any]]:
    if path.suffix.lower() != ".csv":
        raise DatasetError("Expected AnnoMI simple or full CSV (.csv)")
    groups: dict[str, list[dict]] = defaultdict(list)
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            if not REQUIRED.issubset(fields) or len(fields) != len(set(fields)):
                raise DatasetError("Missing or duplicate AnnoMI CSV columns")
            for row in reader:
                if not (row.get("transcript_id") or "").strip():
                    raise DatasetError("Missing transcript_id; session boundary cannot be recovered")
                groups[row["transcript_id"]].append(row)
    except (csv.Error, UnicodeError) as exc:
        raise DatasetError("Invalid AnnoMI CSV source") from exc
    yield from enumerate(groups.values(), 1)


def convert(rows: Any, index: int) -> SourceSession:
    first = rows[0]
    session_meta = {key: first[key] for key in SESSION_FIELDS}
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise DatasetError("AnnoMI CSV row has an incorrect number of fields")
        if any(row[key] != session_meta[key] for key in SESSION_FIELDS):
            raise DatasetError("Conflicting AnnoMI session metadata")
        try:
            uid = int(row["utterance_id"])
        except ValueError as exc:
            raise DatasetError("Invalid AnnoMI utterance_id") from exc
        if uid < 0:
            raise DatasetError("Invalid AnnoMI utterance_id")
        if "annotator_id" in row and not row["annotator_id"].strip():
            raise DatasetError("Missing AnnoMI annotator identifier")
        grouped[uid].append(row)
    turns = []
    for _uid, annotation_rows in sorted(grouped.items()):
        original = annotation_rows[0]
        if any(any(row[k] != original[k] for k in TURN_FIELDS) for row in annotation_rows):
            raise DatasetError("Conflicting AnnoMI utterances share an identifier")
        # Full releases repeat speech for different annotators. Never repeat it
        # in the transcript or collapse disagreements to an invented consensus.
        annotators = [row.get("annotator_id") for row in annotation_rows]
        if len(set(annotators)) != len(annotators):
            raise DatasetError("Duplicate AnnoMI utterance/annotator identifier")
        speaker = role(original["interlocutor"], {"therapist": "therapist", "client": "patient"})
        extras = [{k: v for k, v in row.items() if k not in SESSION_FIELDS
                   and k not in {"utterance_text", "utterance_id"}} for row in annotation_rows]
        turns.append(utterance(speaker, original["utterance_text"], original["utterance_id"], extras))
    session_meta["release"] = "full" if "annotator_id" in first else "simple"
    return SourceSession(str(first["transcript_id"]), str(first["transcript_id"]), turns, session_meta)


ADAPTER = Adapter("annomi", "AnnoMI-full.csv", "annomi-csv-simple-or-full-v1",
                  "https://github.com/uccollab/AnnoMI", "Public Domain (2023 paper, Data Availability)",
                  "human_demonstration", records, convert)
