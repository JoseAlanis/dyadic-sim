"""Validate item scores, evidence states and patient quotations."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

NOT_ASSESSABLE = "not_assessable"

EvidenceStatus = Literal["reported", "denied", "not_mentioned"]
EVIDENCE_STATUSES: tuple[str, ...] = ("reported", "denied", "not_mentioned")

# Why an item carries no score.
NotAssessableReason = Literal[
    "not_mentioned",          # no evidence
    "insufficient_detail",    # too vague to score
    "observer_rated_item",    # requires observation
]

# Keep inference failures distinct from ratings.
JudgementOutcome = Literal["scored", "not_assessable", "error"]


class JudgementValidationError(ValueError):
    """Raw output that cannot be turned into a valid item judgement."""


@dataclass
class QuoteCheck:
    """Whether one quotation occurs verbatim in the patient's speech."""

    quote: str
    grounded: bool
    turns: list[int] = field(default_factory=list)


@dataclass
class ItemJudgement:
    """The judge's validated answer for one questionnaire item."""

    instrument: str
    item: str
    item_number: int
    outcome: JudgementOutcome
    evidence_status: EvidenceStatus | None
    score: int | None
    not_assessable_reason: NotAssessableReason | None = None
    quotes: list[str] = field(default_factory=list)
    quote_checks: list[QuoteCheck] = field(default_factory=list)
    rationale: str = ""
    attempts: int = 0
    validation_notes: list[str] = field(default_factory=list)
    error: str | None = None
    raw_responses: list[str] = field(default_factory=list)

    @property
    def assessable(self) -> bool:
        return self.outcome == "scored"

    @property
    def all_quotes_grounded(self) -> bool | None:
        """None when there is nothing to check."""
        if not self.quote_checks:
            return None
        return all(check.grounded for check in self.quote_checks)

    @property
    def score_label(self) -> int | str | None:
        """The score, or the literal ``not_assessable``; None only on error."""
        if self.outcome == "scored":
            return self.score
        if self.outcome == "not_assessable":
            return NOT_ASSESSABLE
        return None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["assessable"] = self.assessable
        data["score_label"] = self.score_label
        data["all_quotes_grounded"] = self.all_quotes_grounded
        return data


@dataclass
class ParsedJudgement:
    """Output of `validate_response` before quote grounding is applied."""

    evidence_status: EvidenceStatus
    score: int | None
    not_assessable_reason: NotAssessableReason | None
    quotes: list[str]
    rationale: str
    notes: list[str] = field(default_factory=list)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(content: str) -> dict[str, Any]:
    """Extract a JSON object, allowing fences or surrounding prose."""
    text = _FENCE.sub("", (content or "").strip())
    if not text:
        raise JudgementValidationError("empty response")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise JudgementValidationError("response contains no JSON object") from None
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            raise JudgementValidationError(f"invalid JSON: {exc.msg}") from None
    if not isinstance(value, dict):
        raise JudgementValidationError("response is not a JSON object")
    return value


def _normalise_status(value: Any) -> EvidenceStatus:
    status = re.sub(r"[\s-]+", "_", str(value or "").strip().lower())
    if status not in EVIDENCE_STATUSES:
        raise JudgementValidationError(
            f"evidence_status must be one of {list(EVIDENCE_STATUSES)}, got {value!r}"
        )
    return status  # type: ignore[return-value]


def _normalise_score(value: Any, score_range: tuple[int, int]) -> int | None:
    """Integer score, or None for not_assessable. Rejects anything ambiguous."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower().replace(" ", "_").replace("-", "_")
        if text in {NOT_ASSESSABLE, "na", "n/a", "null", "none"}:
            return None
        try:
            value = float(text)
        except ValueError:
            raise JudgementValidationError(
                f"score must be an integer or {NOT_ASSESSABLE!r}, got {value!r}"
            ) from None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JudgementValidationError(f"score must be an integer, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise JudgementValidationError(f"score must be a whole number, got {value!r}")
        value = int(value)
    low, high = score_range
    if not low <= value <= high:
        raise JudgementValidationError(f"score {value} is outside the allowed range {low}-{high}")
    return value


def _normalise_quotes(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise JudgementValidationError("quotes must be a list of strings")
    quotes = []
    for item in value:
        if not isinstance(item, str):
            raise JudgementValidationError("quotes must be a list of strings")
        text = item.strip().strip('"“”').strip()
        if text:
            quotes.append(text)
    return quotes


def validate_response(
    payload: dict[str, Any],
    score_range: tuple[int, int],
    *,
    coerce_unmentioned: bool = False,
) -> ParsedJudgement:
    """Validate evidence and scores, optionally coercing unmentioned items."""
    missing = [key for key in ("evidence_status", "score") if key not in payload]
    if missing:
        raise JudgementValidationError(f"missing keys: {missing}")

    status = _normalise_status(payload["evidence_status"])
    score = _normalise_score(payload["score"], score_range)
    quotes = _normalise_quotes(payload.get("quotes"))
    rationale = str(payload.get("rationale") or "").strip()
    notes: list[str] = []
    low = score_range[0]

    if status == "not_mentioned":
        if score is not None:
            if not coerce_unmentioned:
                raise JudgementValidationError(
                    "evidence_status 'not_mentioned' requires score 'not_assessable': "
                    "missing evidence must not be scored as absence"
                )
            notes.append(f"coerced score {score} to not_assessable for not_mentioned item")
            score = None
        if quotes:
            notes.append("dropped quotes given for a not_mentioned item")
            quotes = []
        return ParsedJudgement(status, None, "not_mentioned", quotes, rationale, notes)

    if not quotes:
        raise JudgementValidationError(
            f"evidence_status {status!r} requires at least one verbatim patient quote"
        )

    if status == "denied":
        if score is None:
            raise JudgementValidationError(
                "an explicit denial is evidence: score it at the bottom of the scale"
            )
        if score != low:
            raise JudgementValidationError(
                f"evidence_status 'denied' requires score {low}, got {score}; "
                "use 'reported' if the patient describes any degree of the symptom"
            )
        return ParsedJudgement(status, score, None, quotes, rationale, notes)

    # reported
    reason = "insufficient_detail" if score is None else None
    return ParsedJudgement(status, score, reason, quotes, rationale, notes)
