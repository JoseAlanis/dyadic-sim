"""Rate questionnaire items, validate evidence and summarise scores."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dyadic_sim.scoring.rubric_judge.backends import JudgeBackend
from dyadic_sim.scoring.rubric_judge.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_item_prompt,
    prompt_fingerprint,
    retry_feedback,
)
from dyadic_sim.scoring.rubric_judge.rubrics import (
    RUBRICS,
    RubricInstrument,
    RubricItem,
    get_rubric,
)
from dyadic_sim.scoring.rubric_judge.schema import (
    ItemJudgement,
    JudgementValidationError,
    parse_json_object,
    validate_response,
)
from dyadic_sim.scoring.rubric_judge.transcript import (
    ContextMode,
    Utterance,
    check_quotes,
    patient_utterances,
    render_transcript,
    session_utterances,
)
from dyadic_sim.scoring.transcript_parser import load_session_source

log = logging.getLogger(__name__)

SCHEMA_VERSION = "rubric-judge-1.1"


@dataclass(frozen=True)
class RubricJudgeConfig:
    """Everything besides the model that determines a judge output."""

    instruments: tuple[str, ...] = tuple(RUBRICS)
    context_mode: ContextMode = "with_therapist"
    max_attempts: int = 3
    """Attempts per item when the answer is malformed or breaks a rule."""
    coerce_unmentioned_on_last_attempt: bool = True
    """Coerce unmentioned scores to not_assessable on the final attempt."""
    rate_observer_items: bool = False
    """Allow observer-rated items despite the lack of visual evidence."""
    keep_raw_responses: bool = True

    def __post_init__(self) -> None:
        for key in self.instruments:
            get_rubric(key)
        if self.context_mode not in ("with_therapist", "patient_only"):
            raise ValueError(f"Unknown context_mode {self.context_mode!r}")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    def rubrics(self) -> list[RubricInstrument]:
        return [get_rubric(key) for key in self.instruments]


class RubricJudge:
    """Rate transcripts against MADRS, GAD-7 and OASIS item rubrics."""

    def __init__(self, backend: JudgeBackend, config: RubricJudgeConfig | None = None):
        self.backend = backend
        self.config = config or RubricJudgeConfig()

    def judge_item(
        self,
        instrument: RubricInstrument,
        item: RubricItem,
        utterances: list[Utterance],
        transcript_text: str | None = None,
    ) -> ItemJudgement:
        base = {"instrument": instrument.key, "item": item.key, "item_number": item.number}
        if item.observer_rated and not self.config.rate_observer_items:
            return ItemJudgement(
                **base,
                outcome="not_assessable",
                evidence_status=None,
                score=None,
                not_assessable_reason="observer_rated_item",
                rationale="Rated from observation of the patient; a transcript cannot provide it.",
            )

        patients = patient_utterances(utterances)
        if transcript_text is None:
            transcript_text = render_transcript(utterances, self.config.context_mode)
        user = build_item_prompt(instrument, item, transcript_text)
        raw: list[str] = []
        last_error = "no attempt made"

        for attempt in range(1, self.config.max_attempts + 1):
            last = attempt == self.config.max_attempts
            try:
                result = self.backend.complete(SYSTEM_PROMPT, user)
            except Exception as exc:  # noqa: BLE001 - record model failures
                last_error = f"inference error: {type(exc).__name__}"
                log.warning("%s/%s attempt %d: %s", instrument.key, item.key, attempt, last_error)
                continue
            raw.append(result.content)
            try:
                parsed = validate_response(
                    parse_json_object(result.content),
                    instrument.score_range,
                    coerce_unmentioned=last and self.config.coerce_unmentioned_on_last_attempt,
                )
            except JudgementValidationError as exc:
                last_error = str(exc)
                user = build_item_prompt(instrument, item, transcript_text) + retry_feedback(last_error)
                continue

            checks = check_quotes(parsed.quotes, patients)
            return ItemJudgement(
                **base,
                outcome="scored" if parsed.score is not None else "not_assessable",
                evidence_status=parsed.evidence_status,
                score=parsed.score,
                not_assessable_reason=parsed.not_assessable_reason,
                quotes=parsed.quotes,
                quote_checks=checks,
                rationale=parsed.rationale,
                attempts=attempt,
                validation_notes=parsed.notes,
                raw_responses=raw if self.config.keep_raw_responses else [],
            )

        return ItemJudgement(
            **base,
            outcome="error",
            evidence_status=None,
            score=None,
            attempts=self.config.max_attempts,
            error=last_error,
            raw_responses=raw if self.config.keep_raw_responses else [],
        )

    def judge_utterances(self, utterances: list[Utterance]) -> dict[str, Any]:
        """Item judgements and totals for every configured instrument."""
        if not patient_utterances(utterances):
            raise ValueError("Transcript has no patient utterances to rate")
        transcript_text = render_transcript(utterances, self.config.context_mode)
        instruments: dict[str, Any] = {}
        for rubric in self.config.rubrics():
            judgements = [
                self.judge_item(rubric, item, utterances, transcript_text) for item in rubric.items
            ]
            instruments[rubric.key] = {
                "instrument": rubric.describe(),
                "items": {j.item: j.to_dict() for j in judgements},
                "summary": summarise(rubric, judgements),
            }
        return instruments

    def assess_session(self, path: str | Path) -> dict[str, Any]:
        """Rate one saved session directory (or its ``transcript.jsonl``)."""
        source = load_session_source(path)
        utterances = session_utterances(source.metadata, source.transcript)
        instruments = self.judge_utterances(utterances)
        return {
            "schema_version": SCHEMA_VERSION,
            "assessor": "llm_rubric_judge",
            "session_id": source.metadata.get("session_id", source.session_dir.name),
            "created_at": datetime.now(UTC).isoformat(),
            "provenance": self.provenance(),
            "session_condition": {
                # Injected experimental conditions, not clinical ratings.
                "case_name": source.metadata.get("case_name"),
                "patient_symptom_levels": source.metadata.get("patient_symptom_levels"),
                "patient_model": source.metadata.get("patient_model"),
                "therapist_model": source.metadata.get("therapist_model"),
                "generation_version": source.metadata.get("generation_version"),
            },
            "n_patient_utterances": len(patient_utterances(utterances)),
            "instruments": instruments,
            "warnings": [
                "Research-only automatic ratings of a synthetic transcript; not a clinical assessment.",
                "Questionnaire anchors are applied to a conversation that did not administer the questionnaire.",
            ],
        }

    def provenance(self) -> dict[str, Any]:
        return {
            "judge_config": asdict(self.config),
            "model": self.backend.describe(),
            "prompt_version": PROMPT_VERSION,
            "prompt_fingerprint": prompt_fingerprint(self.config.rubrics()),
        }

    def fingerprint(self) -> dict[str, Any]:
        """What must match for a cached output to be reused."""
        model = self.backend.describe()
        # Normalise tuples to lists for saved-cache comparisons.
        return json.loads(json.dumps({
            "schema_version": SCHEMA_VERSION,
            "prompt_fingerprint": prompt_fingerprint(self.config.rubrics()),
            "model": model.get("model"),
            "provider": model.get("provider"),
            "model_digest": model.get("model_digest"),
            "temperature": model.get("temperature"),
            "seed": model.get("seed"),
            "judge_config": asdict(self.config),
        }))


@dataclass
class InstrumentSummary:
    n_items: int
    n_scored: int
    n_not_assessable: int
    n_error: int
    not_assessable_reasons: dict[str, int] = field(default_factory=dict)
    partial_total: int | None = None
    """Sum over scored items only; never imputed."""
    complete_total: int | None = None
    """Sum over all items, only when every item was scored."""
    n_items_with_ungrounded_quotes: int = 0


def summarise(rubric: RubricInstrument, judgements: Iterable[ItemJudgement]) -> dict[str, Any]:
    judgements = list(judgements)
    scored = [j for j in judgements if j.outcome == "scored"]
    reasons: dict[str, int] = {}
    for j in judgements:
        if j.outcome == "not_assessable" and j.not_assessable_reason:
            reasons[j.not_assessable_reason] = reasons.get(j.not_assessable_reason, 0) + 1
    partial = sum(j.score for j in scored if j.score is not None) if scored else None
    summary = InstrumentSummary(
        n_items=len(judgements),
        n_scored=len(scored),
        n_not_assessable=sum(j.outcome == "not_assessable" for j in judgements),
        n_error=sum(j.outcome == "error" for j in judgements),
        not_assessable_reasons=reasons,
        partial_total=partial,
        complete_total=partial if len(scored) == len(rubric.items) else None,
        n_items_with_ungrounded_quotes=sum(j.all_quotes_grounded is False for j in judgements),
    )
    return asdict(summary)
