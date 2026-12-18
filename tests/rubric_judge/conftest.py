"""Shared fakes for rubric-judge tests: no model, no network."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dyadic_sim.scoring.rubric_judge.backends import CompletionResult


class ScriptedBackend:
    """Returns queued replies in order (str, or an Exception to raise)."""

    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> CompletionResult:
        self.calls.append((system, user))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return CompletionResult(content=reply, model=self.model)

    def describe(self):
        return {"provider": "fake", "model": self.model, "temperature": 0.0, "seed": 0}


# Item key -> words that, in a patient line, count as reporting it.
KEYWORDS = {
    "reported_sadness": ("sad", "low"),
    "reduced_sleep": ("sleep",),
    "inner_tension": ("tense",),
}


class KeywordBackend:
    """Score keyword matches in patient lines for deterministic tests."""

    model = "keyword-fake"

    def complete(self, system: str, user: str) -> CompletionResult:
        item = re.search(r"^ITEM \d+: (.+)$", user, re.MULTILINE).group(1).lower().replace(" ", "_")
        high = int(re.search(r"the highest is (\d+)", user).group(1))
        patient = re.findall(r"^\[PATIENT t\d+\] (.+)$", user, re.MULTILINE)
        if item == "reduced_sleep" and any("sleep fine" in line for line in patient):
            line = next(line for line in patient if "sleep fine" in line)
            return self._reply("denied", 0, [line])
        hits = [line for line in patient if any(k in line.lower() for k in KEYWORDS.get(item, ()))]
        if not hits:
            return self._reply("not_mentioned", "not_assessable", [])
        return self._reply("reported", min(high, 2 * len(hits) - 1), [hits[0][:60]])

    def _reply(self, status, score, quotes):
        payload = {"evidence_status": status, "score": score, "quotes": quotes, "rationale": "fake"}
        return CompletionResult(content=json.dumps(payload), model=self.model)

    def describe(self):
        return {"provider": "fake", "model": self.model, "temperature": 0.0, "seed": 0}


def write_session(root: Path, session_id: str, patient_lines: list[str], *,
                  case_name: str = "t_no_complaint_no_symptoms_run_1",
                  levels: dict[str, str] | None = None) -> Path:
    session = root / session_id
    session.mkdir(parents=True)
    (session / "metadata.json").write_text(json.dumps({
        "session_id": session_id,
        "case_name": case_name,
        "patient_symptom_levels": levels or {},
        "initial_patient_prompt": "What brings you in?",
        "patient_model": "gen-model",
        "therapist_model": "gen-model",
        "generation_version": 6,
    }))
    rows = [
        {"turn": i + 1, "patient_text": text, "therapist_text": f"Therapist reply {i + 1}."}
        for i, text in enumerate(patient_lines)
    ]
    (session / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return session


@pytest.fixture
def scripted():
    return ScriptedBackend


@pytest.fixture
def keyword_backend():
    return KeywordBackend()


@pytest.fixture
def make_session():
    return write_session
