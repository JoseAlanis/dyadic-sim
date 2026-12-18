"""Reconcile the archived and new pilot assessments with their source sessions."""

import json
import os
from pathlib import Path

import pandas as pd

from dyadic_sim.experiments.rubric_judge_eval.design import PHQ_TARGETS
from dyadic_sim.scoring.rubric_judge.rubrics import get_rubric

root = Path(os.environ.get("V6_PILOT_OUT", "data/results/v6-assessor-comparison"))
mdir = Path("data/mistral_v6_1T7Te0OL")
qdir = Path("data/saia_patient_v6_PzpsJyfJ")
ldir = Path("data/assessor_v6_wdO3kRWV")
old = Path("data/results/rubric_judge_eval")
dmodel = "deepseek-v4.1-flash-1017"
qmodel = "qwen2.5:14b"
data = []
hashes = {}
conditions = {}
for label, base, folder, patient, therapist, model in [
    ("local", mdir, mdir / old / "v6/sessions", "mistral-nemo", "mistral-nemo", qmodel),
    (
        "mistral",
        mdir,
        mdir / old / "saia/sessions",
        "mistral-nemo",
        "mistral-nemo",
        dmodel,
    ),
    (
        "qwen",
        qdir,
        qdir / old / "saia/sessions",
        "qwen3.5-397b-a17b",
        "mistral-nemo",
        dmodel,
    ),
    ("llama", ldir, root / "llama", "llama3.1", "llama3.1", dmodel),
]:
    files = sorted(folder.glob("*/rubric_scores.json"))
    if len(files) != 10:
        raise ValueError(
            f"Expected 10 scored sessions under {folder}, found {len(files)}"
        )
    for f in files:
        row = json.loads(f.read_text())
        sid = row["session_id"]
        assert sid == f.parent.name
        path = base / "data/sessions" / sid
        meta = json.loads((path / "metadata.json").read_text())
        assert (
            meta["patient_model"] == patient
            and meta["therapist_model"] == therapist
            and meta["turn_count"] == 10
            and meta["generation_version"] == 6
        )
        assert len((path / "transcript.jsonl").read_text().splitlines()) == 10
        fp = row["fingerprint"]
        assert fp["model"] == model and fp == hashes.setdefault(model, fp)
        cond = row["session_condition"]
        assert cond["case_name"] == meta["case_name"]
        levels = cond["patient_symptom_levels"]
        assert levels == meta["patient_symptom_levels"] and (
            set(levels) == set(PHQ_TARGETS)
            or (not levels and "no_symptoms" in cond["case_name"])
        )
        pos = [k for k, v in levels.items() if v != "not at all"]
        assert len(pos) <= 1
        k = pos[0] if pos else "none"
        assert k == "none" or levels[k] == "nearly every day"
        check = [
            cond["case_name"],
            levels,
            meta["initial_patient_prompt"],
            meta["orientation"],
        ]
        assert check == conditions.setdefault(k, check)
        for instrument, block in row["instruments"].items():
            rubric = get_rubric(instrument)
            for it in rubric.items:
                if it.observer_rated:
                    continue
                val = block["items"][it.key]
                score = val["score"]
                assert val["outcome"] in ("scored", "not_assessable")
                assert (val["outcome"] == "scored") == (score is not None)
                assert score is None or 0 <= score <= rubric.score_range[1]
                data.append(
                    {
                        "panel": label,
                        "patient": patient,
                        "therapist": therapist,
                        "assessor": model,
                        "session_id": sid,
                        "condition": k,
                        "instrument": instrument,
                        "item": it.key,
                        "max_score": rubric.score_range[1],
                        "target": k != "none" and PHQ_TARGETS[k][0].item == it.key,
                        "score": score,
                        "status": val["evidence_status"],
                        "outcome": val["outcome"],
                        "attempts": val["attempts"],
                        "all_quotes_grounded": val["all_quotes_grounded"],
                        "rationale": val["rationale"],
                    }
                )
a = pd.DataFrame(data)
assert len(hashes) == 2 and len({f["prompt_fingerprint"] for f in hashes.values()}) == 1
assert not a.duplicated(["panel", "condition", "item"]).any()
assert set(a[a.panel == "local"].session_id) == set(a[a.panel == "mistral"].session_id)
assert a.groupby("panel").size().eq(210).all()
assert a.groupby("panel").target.sum().eq(9).all()
assert a.session_id.nunique() == (a.panel.nunique() - 1) * 10
assert not set(a.session_id) & set(
    pd.read_csv("data/v6_replications/index.csv").session_id
)
for lab, ref in [
    ("mistral", mdir / "saia/ratings.csv"),
    ("local", mdir / "ratings.csv"),
    ("qwen", qdir / "saia/ratings.csv"),
]:
    b = pd.read_csv(ref)
    join = a[a.panel == lab].merge(
        b, on=["session_id", "instrument", "item"], validate="1:1"
    )
    assert (
        len(join) == 210
        and (join.score_x.fillna(-1) == join.score_y.fillna(-1)).all()
        and (join.target == join.is_target).all()
    )
a.to_csv(root / "pilot-items.csv", index=False)
for key, t in a.groupby("panel"):
    print(
        key,
        "numeric",
        t.score.count(),
        "positive",
        t.score.gt(0).sum(),
        "target",
        t[t.target].score.gt(0).sum(),
        "control",
        t[t.condition == "none"].score.gt(0).sum(),
        "attempts",
        t.attempts.sum(),
    )
    print(t[t.target][["condition", "score", "status"]].to_string(index=False))
