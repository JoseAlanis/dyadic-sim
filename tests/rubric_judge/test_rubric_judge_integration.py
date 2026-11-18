"""Integration tests: sessions on disk -> judge -> outputs -> evaluation metrics."""

from __future__ import annotations

import csv
import json

import pytest

from dyadic_sim.cli import evaluate_rubric_judge, rubric_judge
from dyadic_sim.core.vocabulary import KEYS
from dyadic_sim.experiments.rubric_judge_eval import design, metrics
from dyadic_sim.scoring.rubric_judge import RUBRICS, RubricJudge, RubricJudgeConfig
from dyadic_sim.scoring.rubric_judge.batch import assess_many, result_path


def test_assess_session_produces_complete_structured_output(tmp_path, keyword_backend, make_session):
    session = make_session(tmp_path, "session_a", [
        "I feel sad most days.", "I can't sleep at all.", "Honestly I feel low and sad all the time."])
    result = RubricJudge(keyword_backend).assess_session(session)

    assert result["session_id"] == "session_a"
    assert "source_path" not in result
    assert str(tmp_path) not in json.dumps(result)
    assert set(result["instruments"]) == set(RUBRICS)
    madrs = result["instruments"]["madrs"]
    assert set(madrs["items"]) == {item.key for item in RUBRICS["madrs"].items}
    sadness = madrs["items"]["reported_sadness"]
    assert (sadness["outcome"], sadness["evidence_status"], sadness["score"]) == ("scored", "reported", 3)
    assert sadness["all_quotes_grounded"] is True
    assert madrs["items"]["suicidal_thoughts"]["score_label"] == "not_assessable"
    summary = madrs["summary"]
    assert summary["n_scored"] == 2  # sadness and sleep
    assert summary["complete_total"] is None  # never imputed
    assert summary["partial_total"] == 3 + 1
    assert summary["not_assessable_reasons"]["observer_rated_item"] == 1
    assert result["provenance"]["prompt_fingerprint"].startswith("sha256:")
    assert result["session_condition"]["patient_model"] == "gen-model"
    json.dumps(result)  # serialisable


def test_explicit_denial_scores_zero_but_silence_does_not(tmp_path, keyword_backend, make_session):
    denied = make_session(tmp_path, "session_d", ["I sleep fine, thanks."])
    silent = make_session(tmp_path, "session_s", ["The garage is coming along."])
    judge = RubricJudge(keyword_backend, RubricJudgeConfig(instruments=("madrs",)))
    sleep_d = judge.assess_session(denied)["instruments"]["madrs"]["items"]["reduced_sleep"]
    sleep_s = judge.assess_session(silent)["instruments"]["madrs"]["items"]["reduced_sleep"]
    assert (sleep_d["evidence_status"], sleep_d["score"]) == ("denied", 0)
    assert (sleep_s["evidence_status"], sleep_s["score_label"]) == ("not_mentioned", "not_assessable")


def test_batch_reuses_cache_only_for_identical_setup(tmp_path, keyword_backend, make_session):
    sessions = [make_session(tmp_path / "s", "session_1", ["sad"])]
    out = tmp_path / "out"
    judge = RubricJudge(keyword_backend, RubricJudgeConfig(instruments=("gad7",)))
    first, _ = assess_many(judge, sessions, out)
    second, _ = assess_many(judge, sessions, out)
    assert first[0]["created_at"] == second[0]["created_at"]
    other = RubricJudge(keyword_backend, RubricJudgeConfig(instruments=("oasis",)))
    third, _ = assess_many(other, sessions, out)
    assert set(third[0]["instruments"]) == {"oasis"}
    assert result_path(out, "session_1").exists()


def test_batch_reports_unreadable_sessions_and_continues(tmp_path, keyword_backend, make_session, caplog):
    good = make_session(tmp_path, "session_ok", ["sad"])
    broken = tmp_path / "session_broken"
    broken.mkdir()
    results, failures = assess_many(RubricJudge(keyword_backend), [broken, good], tmp_path / "out")
    assert [r["session_id"] for r in results] == ["session_ok"]
    assert failures == [("session_broken", "FileNotFoundError")]
    assert str(tmp_path) not in json.dumps(failures)
    assert str(tmp_path) not in caplog.text


def test_rubric_judge_cli_writes_json_and_csv(tmp_path, monkeypatch, keyword_backend, make_session):
    make_session(tmp_path / "sessions", "session_1", ["I am so tense and sad."])
    monkeypatch.setattr(rubric_judge, "build_backend", lambda config: keyword_backend)
    code = rubric_judge.main(["--sessions-dir", str(tmp_path / "sessions"), "--output-dir",
                              str(tmp_path / "out"), "--experiment-name", "t", "--instruments", "madrs"])
    assert code == 0
    with (tmp_path / "out" / "t" / "items.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10
    tension = next(r for r in rows if r["item"] == "inner_tension")
    assert tension["score_label"] == "1" and tension["all_quotes_grounded"] == "True"


def test_every_phq_symptom_targets_existing_items():
    assert set(design.PHQ_TARGETS) == set(KEYS)
    for targets in design.PHQ_TARGETS.values():
        for target in targets:
            RUBRICS[target.instrument].item(target.item)


@pytest.mark.parametrize(
    ("case_name", "expected"),
    [("pilot_no_complaint_sleep_problems_run_3", "no_complaint"),
     ("pilotdose_no_complaint_no_symptoms_run_1", "no_complaint"),
     ("no_complaint", "no_complaint"),
     ("x_feeling_off_low_energy_run_2", "feeling_off"),
     ("something_else", None)],
)
def test_base_case_parsing(case_name, expected):
    assert design.base_case_of(case_name, ["no_complaint", "feeling_off", "afraid_of_dogs"]) == expected


def _corpus(tmp_path, make_session):
    """Controls plus sleep injected at levels 1-3, with expression rising by level."""
    root = tmp_path / "sessions"
    levels = {1: "several days", 2: "more than half the days", 3: "nearly every day"}
    for run in range(2):
        make_session(root, f"session_c{run}", ["The garage is fine.", "I sleep fine."],
                     case_name=f"p_no_complaint_no_symptoms_run_{run}")
        for level, frequency in levels.items():
            lines = ["Work is ok."] + ["I don't sleep well." for _ in range(level)]
            make_session(root, f"session_l{level}r{run}", lines,
                         case_name=f"p_no_complaint_sleep_problems_run_{run}",
                         levels={"sleep_problems": frequency})
    make_session(root, "session_other", ["sad"], case_name="p_feeling_off_no_symptoms_run_1")
    return root


def test_selection_is_stratified_seeded_and_filtered(tmp_path, make_session):
    conditions = design.discover([_corpus(tmp_path, make_session)], ["no_complaint", "feeling_off"])
    picked = design.select(conditions, base_case="no_complaint", per_cell=1, seed=7)
    assert sorted((c.injected_symptom, c.level) for c in picked) == [
        ("none", 0), ("sleep_problems", 1), ("sleep_problems", 2), ("sleep_problems", 3)]
    again = design.select(conditions, base_case="no_complaint", per_cell=1, seed=7)
    assert [c.session_id for c in picked] == [c.session_id for c in again]


def test_metrics_on_a_synthetic_corpus(tmp_path, keyword_backend, make_session):
    root = _corpus(tmp_path, make_session)
    conditions = design.select(design.discover([root], ["no_complaint"]),
                               base_case="no_complaint", per_cell=5, seed=1)
    judge = RubricJudge(keyword_backend, RubricJudgeConfig(instruments=("madrs",)))
    results, _ = assess_many(judge, [c.session_dir for c in conditions], tmp_path / "out")
    by_id = {c.session_id: c for c in conditions}
    rows = [row for r in results for row in metrics.judge_rows(r, by_id[r["session_id"]])]
    # A fake MADRS-BERT output for one session, paired on the same items.
    bert = {"topics": {"Schlaf": {"raw_session_score": 2.6, "rounded_session_score": 3},
                       "Suizid": {"raw_session_score": None, "rounded_session_score": None}}}
    rows += metrics.bert_rows(bert, by_id["session_l2r0"])
    out = metrics.evaluate(metrics.long_table(rows), seed=1)

    dose = next(d for d in out["dose_response"] if d["rater"] == metrics.JUDGE)
    assert dose["item"] == "reduced_sleep"
    assert [c["level"] for c in dose["levels"]] == [0, 1, 2, 3]
    assert dose["levels"][0]["mean_score"] == 0  # controls deny ("I sleep fine")
    assert dose["spearman_level_score"] > 0.9 and dose["means_non_decreasing"] is True

    spec = next(s for s in out["specificity"] if s["rater"] == metrics.JUDGE)
    assert spec["off_target_elevated_rate"] == 0.0
    null = next(n for n in out["null_controls"] if n["rater"] == metrics.JUDGE)
    assert null["sessions_with_any_elevated_item"] == 0
    assert out["grounding"][0]["quote_grounded_rate"] == 1.0
    observer = [a for a in out["assessability"] if a["item"] == "apparent_sadness"]
    assert all(a["not_assessable_reasons"] == {"observer_rated_item": a["n"]} for a in observer)
    paired = out["madrs_bert_comparison"][0]
    assert (paired["n_paired_sessions"], paired["n_item_pairs"], paired["both_scored"]) == (1, 2, 1)


def test_evaluate_cli_end_to_end(tmp_path, monkeypatch, keyword_backend, make_session):
    root = _corpus(tmp_path, make_session)
    bert_dir = tmp_path / "bert" / "session_l3r0"
    bert_dir.mkdir(parents=True)
    (bert_dir / "symptom_scores.json").write_text(json.dumps(
        {"topics": {"Schlaf": {"raw_session_score": 4.0, "rounded_session_score": 4}}}))
    monkeypatch.setattr(rubric_judge, "build_backend", lambda config: keyword_backend)
    code = evaluate_rubric_judge.main([
        "--sessions-dir", str(root), "--per-cell", "2", "--instruments", "madrs,gad7",
        "--output-dir", str(tmp_path / "eval"), "--experiment-name", "e",
        "--madrs-bert-dir", str(tmp_path / "bert")])
    assert code == 0
    out = tmp_path / "eval" / "e"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run"]["n_sessions"] == 8
    assert summary["run"]["madrs_bert_sessions"] == 1
    assert "madrs_bert_dir" not in summary["run"]
    assert str(tmp_path) not in json.dumps(summary)
    assert "experimental ground truth" in summary["disclaimer"]
    report = (out / "report.md").read_text()
    assert "Dose-response" in report and "reduced_sleep" in report
    assert (out / "items_long.csv").exists() and (out / "evidence_audit_sample.csv").exists()


def test_evaluate_cli_dry_run_does_not_call_a_model(tmp_path, monkeypatch, make_session):
    root = _corpus(tmp_path, make_session)
    monkeypatch.setattr(rubric_judge, "build_backend", lambda config: pytest.fail("model built"))
    assert evaluate_rubric_judge.main(["--sessions-dir", str(root), "--dry-run"]) == 0
