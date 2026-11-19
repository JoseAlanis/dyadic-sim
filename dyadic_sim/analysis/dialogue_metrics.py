"""Comparable transcript descriptions without synthetic condition assumptions."""

from __future__ import annotations

import re
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from dyadic_sim.analysis.lexicon_detect import detect_session
from dyadic_sim.analysis.quality import is_annotation_only
from dyadic_sim.analysis.symptom_lexicon import MADRS_PATTERNS, PHQ9_PATTERNS
from dyadic_sim.core.external_sessions import external_utterances
from dyadic_sim.scoring.transcript_parser import build_turn_pairs, load_session_source

_WORD = re.compile(r"\b\w+(?:['’]\w+)*\b", re.UNICODE)
METRICS_VERSION = "transcript-description-v1"


def dialogue_utterances(metadata: dict, rows: list[dict]) -> list[dict]:
    """Use native chronology for generated records, explicit roles for imports."""
    if metadata.get("source_kind") == "external":
        return external_utterances(metadata, rows)
    result = []
    opener = metadata.get("initial_patient_prompt")
    if isinstance(opener, str) and opener.strip():
        result.append({"speaker": "therapist", "turn": 0, "text": opener})
    for index, row in enumerate(rows, 1):
        for speaker in ("patient", "therapist"):
            text = row.get(f"{speaker}_text")
            if isinstance(text, str) and text.strip():
                result.append({"speaker": speaker, "turn": row.get("turn", index), "text": text})
    return result


def form_metrics(texts: list[str]) -> dict:
    """Unicode word counts and distinct ratios, with no cross-utterance bigrams."""
    tokens = [_WORD.findall(text.casefold()) for text in texts]
    words = [word for turn in tokens for word in turn]
    bigrams = [(left, right) for turn in tokens for left, right in pairwise(turn)]
    return {
        "utterances": len(texts), "words": len(words),
        "mean_words_per_utterance": len(words) / len(texts) if texts else None,
        "distinct_1": len(set(words)) / len(words) if words else None,
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else None,
        "exact_repeat_fraction": 1 - len(set(texts)) / len(texts) if texts else None,
        "annotation_only_utterances": sum(is_annotation_only(text) for text in texts),
    }


def analyze_session(path: str | Path) -> dict:
    """Reuse the negation-aware lexicon; its hits describe text, not diagnoses."""
    source = load_session_source(path)
    utterances = dialogue_utterances(source.metadata, source.transcript)
    pairs = build_turn_pairs(source, legacy_prompt_fallback=None)
    # Direct patient evidence does not require a therapist opener. This view
    # does not enable those contextless pairs for model-based assessment.
    lexical_pairs = [replace(pair, valid=True) if pair.exclusion_reason == "missing_preceding_therapist_text"
                     else pair for pair in pairs]
    lexical = {}
    for name, patterns in (("phq9", PHQ9_PATTERNS), ("madrs", MADRS_PATTERNS)):
        detections = detect_session(lexical_pairs, patterns)
        lexical[name] = {key: {"detected": hit.detected(), "patient_turns_with_hits": len(hit.turns),
                               "negated_or_unconfirmed_hits": len(hit.negated_hits)}
                         for key, hit in detections.items()}
    external = source.metadata.get("source_kind") == "external"
    return {
        "metrics_version": METRICS_VERSION,
        "session_id": source.metadata["session_id"],
        "source_dataset": source.metadata["source_dataset"] if external else "dyadic-sim",
        "source_kind": "external" if external else "generated",
        "origin": source.metadata["origin"] if external else "synthetic",
        "source_provenance": source.metadata.get("provenance") if external else None,
        "utterances": len(utterances),
        "by_role": {speaker: form_metrics([u["text"] for u in utterances if u["speaker"] == speaker])
                    for speaker in ("patient", "therapist")},
        "lexicon_expression": lexical,
        "assessment_pairs_with_context": sum(pair.valid for pair in pairs),
        "assessment_pairs_without_context": sum(not pair.valid for pair in pairs),
        "interpretation": "Descriptive text metrics and lexical expression; not clinical evidence or symptom ground truth.",
    }
