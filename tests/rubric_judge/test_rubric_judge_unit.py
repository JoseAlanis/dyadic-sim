"""Unit tests: rubrics, output validation, transcript handling, the judge loop."""

from __future__ import annotations

import json

import pytest

from dyadic_sim.scoring.rubric_judge import (
    GAD7_RUBRIC,
    MADRS_RUBRIC,
    OASIS_RUBRIC,
    RUBRICS,
    RubricJudge,
    RubricJudgeConfig,
    backends,
)
from dyadic_sim.scoring.rubric_judge.prompts import (
    SYSTEM_PROMPT,
    build_item_prompt,
    prompt_fingerprint,
)
from dyadic_sim.scoring.rubric_judge.schema import (
    JudgementValidationError,
    parse_json_object,
    validate_response,
)
from dyadic_sim.scoring.rubric_judge.transcript import (
    Utterance,
    check_quote,
    render_transcript,
    session_utterances,
)


@pytest.mark.parametrize(
    ("rubric", "n_items", "score_range", "total_range"),
    [(MADRS_RUBRIC, 10, (0, 6), (0, 60)), (GAD7_RUBRIC, 7, (0, 3), (0, 21)),
     (OASIS_RUBRIC, 5, (0, 4), (0, 20))],
)
def test_rubrics_match_published_structure(rubric, n_items, score_range, total_range):
    assert len(rubric.items) == n_items
    assert rubric.score_range == score_range
    assert rubric.total_range == total_range
    assert [item.number for item in rubric.items] == list(range(1, n_items + 1))
    assert rubric.source


def test_madrs_has_anchors_at_even_points_and_one_observer_item():
    for item in MADRS_RUBRIC.items:
        assert sorted(item.anchors) == [0, 2, 4, 6]
    assert [i.key for i in MADRS_RUBRIC.items if i.observer_rated] == ["apparent_sadness"]


def test_gad7_and_oasis_anchor_every_point():
    for rubric in (GAD7_RUBRIC, OASIS_RUBRIC):
        low, high = rubric.score_range
        for item in rubric.items:
            assert sorted(item.anchors) == list(range(low, high + 1))


def test_item_prompt_contains_anchors_range_and_transcript():
    item = MADRS_RUBRIC.item("reduced_sleep")
    prompt = build_item_prompt(MADRS_RUBRIC, item, "[PATIENT t1] hello")
    assert "Sleep reduced or broken by at least two hours." in prompt
    assert "ALLOWED SCORES: 0, 1, 2, 3, 4, 5, 6" in prompt
    assert "[PATIENT t1] hello" in prompt
    assert "not_assessable" in SYSTEM_PROMPT


def test_prompt_fingerprint_is_stable_and_tracks_rubric_selection():
    all_rubrics = list(RUBRICS.values())
    assert prompt_fingerprint(all_rubrics) == prompt_fingerprint(all_rubrics)
    assert prompt_fingerprint([MADRS_RUBRIC]) != prompt_fingerprint(all_rubrics)


def _valid(**overrides):
    payload = {"evidence_status": "reported", "score": 3, "quotes": ["I barely sleep"],
               "rationale": "r"}
    payload.update(overrides)
    return payload


def test_reported_with_score_and_quote_is_valid():
    parsed = validate_response(_valid(), (0, 6))
    assert (parsed.evidence_status, parsed.score, parsed.not_assessable_reason) == ("reported", 3, None)


@pytest.mark.parametrize("score", ["3", 3.0, " 3 "])
def test_integral_scores_in_other_types_are_accepted(score):
    assert validate_response(_valid(score=score), (0, 6)).score == 3


@pytest.mark.parametrize("score", [7, -1, 2.5, "high", True, [1]])
def test_out_of_range_or_non_integral_scores_are_rejected(score):
    with pytest.raises(JudgementValidationError):
        validate_response(_valid(score=score), (0, 6))


def test_not_mentioned_must_not_be_scored():
    with pytest.raises(JudgementValidationError, match="absence"):
        validate_response(_valid(evidence_status="not_mentioned", score=0, quotes=[]), (0, 6))


def test_not_mentioned_score_is_coerced_only_when_asked():
    parsed = validate_response(
        _valid(evidence_status="not mentioned", score=0, quotes=["x"]), (0, 6), coerce_unmentioned=True
    )
    assert parsed.score is None
    assert parsed.not_assessable_reason == "not_mentioned"
    assert parsed.quotes == []
    assert any("coerced" in note for note in parsed.notes)


def test_denial_is_scored_at_the_minimum_and_needs_a_quote():
    parsed = validate_response(_valid(evidence_status="denied", score=0, quotes=["I sleep fine"]), (0, 6))
    assert parsed.score == 0
    with pytest.raises(JudgementValidationError):
        validate_response(_valid(evidence_status="denied", score=2), (0, 6))
    with pytest.raises(JudgementValidationError):
        validate_response(_valid(evidence_status="denied", score=0, quotes=[]), (0, 6))
    with pytest.raises(JudgementValidationError):
        validate_response(_valid(evidence_status="denied", score="not_assessable"), (0, 6))


def test_reported_without_quotes_is_rejected_and_vague_report_is_not_assessable():
    with pytest.raises(JudgementValidationError, match="quote"):
        validate_response(_valid(quotes=[]), (0, 6))
    parsed = validate_response(_valid(score="not_assessable"), (0, 6))
    assert parsed.score is None
    assert parsed.not_assessable_reason == "insufficient_detail"


def test_unknown_status_and_missing_keys_are_rejected():
    with pytest.raises(JudgementValidationError):
        validate_response(_valid(evidence_status="maybe"), (0, 6))
    with pytest.raises(JudgementValidationError, match="missing"):
        validate_response({"score": 1}, (0, 6))


@pytest.mark.parametrize(
    "content",
    ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! {"a": 1} hope this helps', '  {"a": 1}\n'],
)
def test_parse_json_object_tolerates_fences_and_prose(content):
    assert parse_json_object(content) == {"a": 1}


@pytest.mark.parametrize("content", ["", "no json here", "[1, 2]", '{"a": '])
def test_parse_json_object_rejects_non_objects(content):
    with pytest.raises(JudgementValidationError):
        parse_json_object(content)


def test_utterances_follow_speaking_order():
    metadata = {"initial_patient_prompt": "Hello, what brings you?"}
    rows = [{"turn": 1, "patient_text": "P1", "therapist_text": "T1"},
            {"turn": 2, "patient_text": "P2", "therapist_text": ""}]
    utterances = session_utterances(metadata, rows)
    assert [(u.speaker, u.turn, u.text) for u in utterances] == [
        ("therapist", 0, "Hello, what brings you?"), ("patient", 1, "P1"),
        ("therapist", 1, "T1"), ("patient", 2, "P2")]
    assert "THERAPIST" not in render_transcript(utterances, "patient_only")
    assert "[THERAPIST t0]" in render_transcript(utterances)


def test_quote_grounding_is_verbatim_but_tolerant_of_case_space_and_ellipsis():
    patients = [Utterance("patient", 3, "I can’t sleep.  I wake at 4am every night, it's awful.")]
    assert check_quote("I can't sleep", patients).grounded
    assert check_quote("i WAKE at 4am   every night", patients).turns == [3]
    assert check_quote("I can't sleep... it's awful", patients).grounded
    assert not check_quote("I never sleep", patients).grounded
    assert not check_quote("...", patients).grounded


def test_therapist_words_do_not_ground_a_quote():
    patients = [Utterance("patient", 1, "Fine, thanks.")]
    assert not check_quote("you seem to have trouble sleeping", patients).grounded

UTTERANCES = [Utterance("therapist", 0, "How do you sleep?"),
              Utterance("patient", 1, "Badly. I wake at 3am most nights.")]


def _reply(**payload):
    return json.dumps(payload)


def test_judge_scores_valid_reply_and_checks_quotes(scripted):
    backend = scripted([_reply(evidence_status="reported", score=4,
                               quotes=["I wake at 3am most nights", "made up"], rationale="r")])
    judge = RubricJudge(backend, RubricJudgeConfig(instruments=("madrs",)))
    result = judge.judge_item(MADRS_RUBRIC, MADRS_RUBRIC.item("reduced_sleep"), UTTERANCES)
    assert (result.outcome, result.score, result.attempts) == ("scored", 4, 1)
    assert [c.grounded for c in result.quote_checks] == [True, False]
    assert result.all_quotes_grounded is False
    assert result.to_dict()["score_label"] == 4


def test_judge_retries_with_feedback_then_succeeds(scripted):
    backend = scripted(["not json", _reply(evidence_status="not_mentioned", score="not_assessable")])
    judge = RubricJudge(backend, RubricJudgeConfig(instruments=("gad7",)))
    result = judge.judge_item(GAD7_RUBRIC, GAD7_RUBRIC.items[0], UTTERANCES)
    assert result.outcome == "not_assessable"
    assert result.score_label == "not_assessable"
    assert result.attempts == 2
    assert "rejected" in backend.calls[1][1]


def test_scored_not_mentioned_is_coerced_only_on_the_last_attempt(scripted):
    bad = _reply(evidence_status="not_mentioned", score=0)
    backend = scripted([bad, bad])
    judge = RubricJudge(backend, RubricJudgeConfig(instruments=("gad7",), max_attempts=2))
    result = judge.judge_item(GAD7_RUBRIC, GAD7_RUBRIC.items[0], UTTERANCES)
    assert result.outcome == "not_assessable"
    assert result.attempts == 2
    assert result.validation_notes


def test_inference_failures_become_item_errors_not_ratings(scripted, tmp_path, caplog):
    detail = f"connection failed: {tmp_path}"
    backend = scripted([ConnectionError(detail), ConnectionError(detail)])
    judge = RubricJudge(backend, RubricJudgeConfig(instruments=("oasis",), max_attempts=2))
    result = judge.judge_item(OASIS_RUBRIC, OASIS_RUBRIC.items[0], UTTERANCES)
    assert result.outcome == "error"
    assert result.score is None and result.score_label is None
    assert "ConnectionError" in result.error
    assert str(tmp_path) not in json.dumps(result.to_dict())
    assert str(tmp_path) not in caplog.text


def test_backend_provenance_omits_server_address(monkeypatch):
    backend = object.__new__(backends.OpenAICompatibleBackend)
    backend.config = backends.BackendConfig()
    backend.model = backend.config.model
    backend._ollama_root = "http://model-server.invalid:11434"
    monkeypatch.setattr(backends, "ollama_model_metadata", lambda root, model: {"model_digest": "abc"})

    info = backend.describe()

    assert info["model_digest"] == "abc"
    assert "base_url" not in info
    assert backend._ollama_root not in json.dumps(info)


def test_observer_rated_item_is_not_sent_to_the_model(scripted):
    backend = scripted([])
    judge = RubricJudge(backend)
    result = judge.judge_item(MADRS_RUBRIC, MADRS_RUBRIC.item("apparent_sadness"), UTTERANCES)
    assert result.not_assessable_reason == "observer_rated_item"
    assert backend.calls == []


def test_config_rejects_unknown_instruments_and_modes():
    with pytest.raises(ValueError):
        RubricJudgeConfig(instruments=("phq9",))
    with pytest.raises(ValueError):
        RubricJudgeConfig(context_mode="everything")
