"""MAGneT release: ordered role/message dialogue, AI client and counselor data."""

from __future__ import annotations

from typing import Any

from dyadic_sim.importers.common import (
    Adapter,
    SourceSession,
    json_records,
    message_list,
    require_object,
)


def convert(record: Any, index: int) -> SourceSession:
    record = require_object(record)
    turns = message_list(record.get("dialogue"), "role")
    metadata = {k: v for k, v in record.items() if k != "dialogue"}
    return SourceSession(f"record-{index:09d}", None, turns, metadata,
                         id_basis="one_based_record_index")


ADAPTER = Adapter("magnet", "MAGneT_dataset.json", "magnet-json-v1",
                  "https://huggingface.co/datasets/UKPLab/MAGneT", "GPL-2.0",
                  "synthetic", json_records, convert)
