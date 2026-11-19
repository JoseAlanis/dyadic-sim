"""Graph2Counsel: distinguish every patient/session/variation combination."""

from __future__ import annotations

from typing import Any

from dyadic_sim.importers.common import (
    Adapter,
    DatasetError,
    SourceSession,
    json_records,
    message_list,
    require_object,
)


def convert(record: Any, index: int) -> SourceSession:
    record = require_object(record)
    for key in ("patient", "session", "variation"):
        if type(record.get(key)) is not int or record[key] < 0:
            raise DatasetError("Missing or invalid Graph2Counsel composite identifier")
    key = f"patient-{record['patient']}-session-{record['session']}-variation-{record['variation']}"
    metadata = {k: v for k, v in record.items() if k != "dialog"}
    # patient identifies the source CPG lineage, not a verified synthetic person.
    return SourceSession(key, key, message_list(record.get("dialog"), "speaker"), metadata)


ADAPTER = Adapter("graph2counsel", "graph2counsel_dataset.json", "graph2counsel-json-v1",
                  "https://huggingface.co/datasets/UKPLab/Graph2Counsel", "CC-BY-SA-4.0",
                  "synthetic", json_records, convert)
