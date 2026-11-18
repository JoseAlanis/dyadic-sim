"""Restore speaking order and check quotations against patient speech."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

from dyadic_sim.scoring.rubric_judge.schema import QuoteCheck

Speaker = Literal["therapist", "patient"]
ContextMode = Literal["with_therapist", "patient_only"]


@dataclass(frozen=True)
class Utterance:
    speaker: Speaker
    turn: int
    text: str


def session_utterances(
    metadata: dict[str, Any], transcript: list[dict[str, Any]]
) -> list[Utterance]:
    """Utterances in speaking order; empty texts are skipped."""
    utterances: list[Utterance] = []
    opening = str(metadata.get("initial_patient_prompt") or "").strip()
    if opening:
        utterances.append(Utterance("therapist", 0, opening))
    for index, row in enumerate(transcript):
        turn = int(row.get("turn", index + 1))
        for speaker, key in (("patient", "patient_text"), ("therapist", "therapist_text")):
            text = str(row.get(key) or "").strip()
            if text:
                utterances.append(Utterance(speaker, turn, text))  # type: ignore[arg-type]
    return utterances


def patient_utterances(utterances: list[Utterance]) -> list[Utterance]:
    return [u for u in utterances if u.speaker == "patient"]


def render_transcript(utterances: list[Utterance], mode: ContextMode = "with_therapist") -> str:
    """Plain-text transcript with turn-tagged speaker labels."""
    lines = []
    for utterance in utterances:
        if mode == "patient_only" and utterance.speaker != "patient":
            continue
        label = "PATIENT" if utterance.speaker == "patient" else "THERAPIST"
        lines.append(f"[{label} t{utterance.turn}] {utterance.text}")
    return "\n".join(lines)


_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")


def normalise_text(text: str) -> str:
    """Case-, quote-style- and whitespace-insensitive form used for matching."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARS).casefold()
    return " ".join(text.split())


def _fragments(quote: str) -> list[str]:
    """Split on ellipses: each part of an elided quote must occur on its own."""
    parts = [normalise_text(part).strip(" .,;:!?\"'") for part in _ELLIPSIS.split(quote)]
    return [part for part in parts if part]


def check_quote(quote: str, patients: list[Utterance]) -> QuoteCheck:
    """A quote is grounded when every fragment occurs in one patient utterance."""
    fragments = _fragments(quote)
    if not fragments:
        return QuoteCheck(quote=quote, grounded=False)
    turns = [
        u.turn
        for u in patients
        if all(fragment in normalise_text(u.text) for fragment in fragments)
    ]
    return QuoteCheck(quote=quote, grounded=bool(turns), turns=turns)


def check_quotes(quotes: list[str], patients: list[Utterance]) -> list[QuoteCheck]:
    return [check_quote(quote, patients) for quote in quotes]
