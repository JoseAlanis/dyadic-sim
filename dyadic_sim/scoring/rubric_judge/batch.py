"""Rate many sessions, reusing outputs produced under an identical setup."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from dyadic_sim.scoring.rubric_judge.assessor import RubricJudge
from dyadic_sim.scoring.rubric_judge.outputs import write_json

log = logging.getLogger(__name__)

RESULT_NAME = "rubric_scores.json"


def result_path(output_root: str | Path, session_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(session_id)).strip("._") or "unknown_session"
    return Path(output_root) / safe / RESULT_NAME


def load_cached(path: Path, fingerprint: dict[str, Any]) -> dict[str, Any] | None:
    """A previous result, only if it was produced with the same fingerprint."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if data.get("fingerprint") == fingerprint else None


def assess_many(
    judge: RubricJudge,
    session_dirs: Iterable[str | Path],
    output_root: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Write session ratings and return results and failed session identifiers."""
    fingerprint = judge.fingerprint()
    results: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    for session_dir in session_dirs:
        session_dir = Path(session_dir)
        path = result_path(output_root, session_dir.name)
        cached = None if overwrite else load_cached(path, fingerprint)
        if cached is not None:
            results.append(cached)
            continue
        try:
            result = judge.assess_session(session_dir)
        except (OSError, ValueError) as exc:
            log.warning("skipping %s: %s", session_dir.name, type(exc).__name__)
            failures.append((session_dir.name, type(exc).__name__))
            continue
        result["fingerprint"] = fingerprint
        write_json(result, result_path(output_root, result["session_id"]))
        results.append(result)
        log.info("rated %s", result["session_id"])
    return results, failures
