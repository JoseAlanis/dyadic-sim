"""CACTUS cactus.json: one script string and CBT/profile fields per record."""

from __future__ import annotations

import re
from typing import Any

from dyadic_sim.importers.common import (
    Adapter,
    DatasetError,
    SourceSession,
    json_records,
    require_object,
    require_text,
    role,
    utterance,
)

# Only published role labels delimit utterances; continuation lines stay intact.
_LABEL = re.compile(r"^[ \t]*(Counselor|Client):[ \t]?(.*)$", re.IGNORECASE)
_OTHER_LABEL = re.compile(r"^[ \t]*[A-Za-z][A-Za-z _-]{0,24}:")


def convert(record: Any, index: int) -> SourceSession:
    record = require_object(record)
    script = require_text(record.get("dialogue"))
    utterances = []
    current: list[str] = []
    label = None

    def finish() -> None:
        if label is not None:
            utterances.append(utterance(
                role(label, {"counselor": "therapist", "client": "patient"}),
                "\n".join(current), str(len(utterances) + 1), [{"source_speaker": label}],
            ))

    for line in script.splitlines():
        match = _LABEL.match(line)
        if match:
            finish()
            label, first = match.groups()
            current = [first]
        elif _OTHER_LABEL.match(line):
            # Reject a possible third speaker rather than attach it to a client.
            raise DatasetError("Unsupported label in CACTUS script")
        elif label is not None:
            current.append(line)
        elif line.strip():
            raise DatasetError("Unlabelled text before CACTUS dialogue")
    finish()
    if not utterances:
        raise DatasetError("No labelled utterances in CACTUS script")
    # There is no source session ID. The row key is explicitly a derived locator.
    return SourceSession(f"record-{index:09d}", None, utterances, dict(record),
                         id_basis="one_based_record_index")


ADAPTER = Adapter("cactus", "cactus.json", "cactus-json-script-v1",
                  "https://huggingface.co/datasets/LangAGI-Lab/cactus", "gpl (card); GPL-2.0 (repository)",
                  "synthetic", json_records, convert)
