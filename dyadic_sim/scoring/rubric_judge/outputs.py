"""Write rubric-judge results: one JSON per session, one flat item CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ITEM_FIELDS = [
    "session_id",
    "instrument",
    "item",
    "item_number",
    "outcome",
    "evidence_status",
    "score",
    "score_label",
    "not_assessable_reason",
    "all_quotes_grounded",
    "quotes",
    "rationale",
    "attempts",
    "error",
]


def write_json(data: dict[str, Any], path: str | Path) -> Path:
    """Atomic JSON write (temporary file, then rename)."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(output)
    return output


def item_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per (instrument, item) of one session result."""
    rows = []
    for instrument in result["instruments"].values():
        for item in instrument["items"].values():
            row = {key: item.get(key) for key in ITEM_FIELDS}
            row["session_id"] = result["session_id"]
            row["quotes"] = " | ".join(item.get("quotes") or [])
            rows.append(row)
    return rows


def write_item_csv(results: list[dict[str, Any]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ITEM_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for result in results:
            writer.writerows(item_rows(result))
    temporary.replace(output)
    return output
