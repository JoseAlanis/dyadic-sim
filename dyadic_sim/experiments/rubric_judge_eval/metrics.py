"""Measure dose response, specificity, grounding and assessability."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from dyadic_sim.experiments.rubric_judge_eval.design import (
    NO_INJECTION,
    PHQ_TARGETS,
    SessionCondition,
)

JUDGE = "llm_judge"
MADRS_BERT = "madrs_bert"

# Map German MADRS-BERT topics to transcript-rated MADRS items.
BERT_TOPIC_TO_ITEM = {
    "Traurigkeit": "reported_sadness",
    "Anspannung": "inner_tension",
    "Schlaf": "reduced_sleep",
    "Appetit": "reduced_appetite",
    "Konzentration": "concentration_difficulties",
    "Antriebslosigkeit": "lassitude",
    "Gefühlslosigkeit": "inability_to_feel",
    "Gedanken": "pessimistic_thoughts",
    "Suizid": "suicidal_thoughts",
}

COLUMNS = [
    "session_id", "base_case", "injected_symptom", "level", "rater", "instrument",
    "item", "outcome", "evidence_status", "score", "elevated", "n_quotes",
    "n_grounded_quotes", "all_quotes_grounded", "not_assessable_reason", "is_target",
]


def _targets(symptom: str) -> set[tuple[str, str]]:
    return {(t.instrument, t.item) for t in PHQ_TARGETS.get(symptom, ())}


def judge_rows(result: dict[str, Any], condition: SessionCondition) -> list[dict[str, Any]]:
    targets = _targets(condition.injected_symptom)
    rows = []
    for instrument_key, instrument in result["instruments"].items():
        low = instrument["instrument"]["score_range"][0]
        for item_key, item in instrument["items"].items():
            checks = item.get("quote_checks") or []
            score = item.get("score") if item["outcome"] == "scored" else None
            rows.append({
                **condition.to_dict(),
                "rater": JUDGE,
                "instrument": instrument_key,
                "item": item_key,
                "outcome": item["outcome"],
                "evidence_status": item.get("evidence_status"),
                "score": score,
                "elevated": None if score is None else score > low,
                "n_quotes": len(checks),
                "n_grounded_quotes": sum(bool(c.get("grounded")) for c in checks),
                "all_quotes_grounded": item.get("all_quotes_grounded"),
                "not_assessable_reason": item.get("not_assessable_reason"),
                "is_target": (instrument_key, item_key) in targets,
            })
    return rows


def bert_rows(result: dict[str, Any], condition: SessionCondition) -> list[dict[str, Any]]:
    """Rows from a MADRS-BERT `symptom_scores.json` (schema 2.0)."""
    targets = _targets(condition.injected_symptom)
    rows = []
    for topic, aggregate in (result.get("topics") or {}).items():
        item = BERT_TOPIC_TO_ITEM.get(topic)
        if item is None:
            continue
        raw = aggregate.get("raw_session_score")
        rows.append({
            **condition.to_dict(),
            "rater": MADRS_BERT,
            "instrument": "madrs",
            "item": item,
            # Preserve missing MADRS-BERT scores.
            "outcome": "scored" if raw is not None else "not_assessable",
            "evidence_status": None,
            "score": raw,
            "elevated": None if raw is None else (aggregate.get("rounded_session_score") or 0) > 0,
            "n_quotes": 0,
            "n_grounded_quotes": 0,
            "all_quotes_grounded": None,
            "not_assessable_reason": None if raw is not None else "no_relevant_turn",
            "is_target": ("madrs", item) in targets,
        })
    return rows


def long_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in COLUMNS:
        if column not in frame:
            frame[column] = None
    return frame[COLUMNS + [c for c in frame.columns if c not in COLUMNS]]


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx = pd.Series(x).rank().to_numpy(dtype=float)
    ry = pd.Series(y).rank().to_numpy(dtype=float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_spearman(
    frame: pd.DataFrame, x: str, y: str, *, seed: int, n_boot: int = 1000
) -> tuple[float | None, float | None]:
    """95% percentile CI, resampling sessions with replacement."""
    if len(frame) < 3:
        return None, None
    rng = np.random.default_rng(seed)
    values = []
    xs, ys = frame[x].to_numpy(dtype=float), frame[y].to_numpy(dtype=float)
    for _ in range(n_boot):
        idx = rng.integers(0, len(frame), len(frame))
        rho = spearman(xs[idx].tolist(), ys[idx].tolist())
        if rho is not None:
            values.append(rho)
    if len(values) < n_boot * 0.5:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _rate(series: pd.Series) -> float | None:
    series = series.dropna()
    return None if series.empty else round(float(series.astype(float).mean()), 4)


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(value, digits)


def dose_response(frame: pd.DataFrame, *, seed: int) -> list[dict[str, Any]]:
    """Per injected symptom, rater and target item: does the score rise with level?"""
    out = []
    symptoms = sorted(set(frame["injected_symptom"]) - {NO_INJECTION, "multiple"})
    for symptom in symptoms:
        for instrument, item in sorted(_targets(symptom)):
            for rater, rater_rows in frame.groupby("rater"):
                rows = rater_rows[
                    rater_rows["injected_symptom"].isin([symptom, NO_INJECTION])
                    & (rater_rows["instrument"] == instrument)
                    & (rater_rows["item"] == item)
                ]
                if rows.empty or rows["level"].nunique() < 2:
                    continue
                by_level = []
                for level, cell in rows.groupby("level"):
                    scored = cell[cell["outcome"] == "scored"]
                    by_level.append({
                        "level": int(level),
                        "n_sessions": len(cell),
                        "n_scored": len(scored),
                        "reported_rate": _rate(cell["evidence_status"].eq("reported"))
                        if rater == JUDGE else None,
                        "elevated_rate_among_scored": _rate(scored["elevated"]),
                        "mean_score": _round(float(scored["score"].mean())) if len(scored) else None,
                    })
                scored = rows[rows["outcome"] == "scored"][["level", "score"]].astype(float)
                rho = spearman(scored["level"].tolist(), scored["score"].tolist())
                low, high = bootstrap_spearman(scored, "level", "score", seed=seed)
                means = [c["mean_score"] for c in by_level if c["mean_score"] is not None]
                out.append({
                    "injected_symptom": symptom,
                    "rater": rater,
                    "instrument": instrument,
                    "item": item,
                    "levels": by_level,
                    "spearman_level_score": _round(rho),
                    "spearman_ci95": [_round(low), _round(high)],
                    "n_scored": len(scored),
                    "means_non_decreasing": all(a <= b for a, b in pairwise(means))
                    if len(means) >= 2 else None,
                })
    return out


def specificity(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare off-target elevation with controls and report quote support."""
    out = []
    controls = frame[frame["injected_symptom"] == NO_INJECTION]
    for (rater, symptom), rows in frame.groupby(["rater", "injected_symptom"]):
        if symptom in (NO_INJECTION, "multiple"):
            continue
        # Include abstentions in the denominator; exclude observer-rated items.
        off = rows[(~rows["is_target"]) & (rows["not_assessable_reason"] != "observer_rated_item")]
        items = set(zip(off["instrument"], off["item"], strict=False))
        ctrl = controls[controls["rater"] == rater]
        mask = np.array([pair in items for pair in zip(ctrl["instrument"], ctrl["item"], strict=False)],
                        dtype=bool)
        ctrl = ctrl.loc[mask]
        elevated = off[off["elevated"].eq(True)]
        injected_rate = _rate(off["elevated"].eq(True)) if len(off) else None
        control_rate = _rate(ctrl["elevated"].eq(True)) if len(ctrl) else None
        out.append({
            "rater": rater,
            "injected_symptom": symptom,
            "n_sessions": int(rows["session_id"].nunique()),
            "off_target_judgements": len(off),
            "off_target_elevated_rate": injected_rate,
            "control_elevated_rate_same_items": control_rate,
            "difference": _round(injected_rate - control_rate)
            if injected_rate is not None and control_rate is not None else None,
            "off_target_elevated_rate_among_scored": _rate(off.loc[off["outcome"] == "scored", "elevated"]),
            "off_target_elevated_items": sorted(
                f"{i}/{k}" for i, k in set(zip(elevated["instrument"], elevated["item"], strict=False))
            ),
            "elevated_with_all_quotes_grounded": _rate(elevated["all_quotes_grounded"])
            if rater == JUDGE else None,
        })
    return out


def null_controls(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """In sessions with nothing injected: how often is any symptom reported?"""
    out = []
    controls = frame[frame["injected_symptom"] == NO_INJECTION]
    for (rater, instrument), rows in controls.groupby(["rater", "instrument"]):
        scored = rows[rows["outcome"] == "scored"]
        elevated = scored[scored["elevated"].eq(True)]
        sessions_elevated = elevated["session_id"].nunique()
        out.append({
            "rater": rater,
            "instrument": instrument,
            "n_sessions": int(rows["session_id"].nunique()),
            "item_elevated_rate_all_items": round(len(elevated) / len(rows), 4) if len(rows) else None,
            "item_elevated_rate_among_scored": _rate(scored["elevated"]),
            "sessions_with_any_elevated_item": int(sessions_elevated),
            "evidence_status_rates": {
                status: round(float((rows["evidence_status"] == status).mean()), 4)
                for status in ("reported", "denied", "not_mentioned")
            } if rater == JUDGE else None,
            "elevated_items_without_grounded_quotes": int((~elevated["all_quotes_grounded"].eq(True)).sum())
            if rater == JUDGE else None,
            "elevated_items": rows.loc[elevated.index, "item"].value_counts().to_dict(),
        })
    return out


def grounding(frame: pd.DataFrame) -> list[dict[str, Any]]:
    judge = frame[(frame["rater"] == JUDGE) & (frame["n_quotes"] > 0)]
    out = []
    for key, rows in [("all", judge), *judge.groupby("instrument"), *judge.groupby("evidence_status")]:
        if rows.empty:
            continue
        quotes = int(rows["n_quotes"].sum())
        out.append({
            "group": key,
            "items_with_quotes": len(rows),
            "quotes": quotes,
            "quote_grounded_rate": round(int(rows["n_grounded_quotes"].sum()) / quotes, 4),
            "items_all_quotes_grounded_rate": _rate(rows["all_quotes_grounded"]),
        })
    return out


def assessability(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Outcome mix per item, split into target / off-target / control rows."""
    judge = frame[frame["rater"] == JUDGE].copy()
    judge["role"] = np.where(
        judge["injected_symptom"] == NO_INJECTION, "control",
        np.where(judge["is_target"], "target", "off_target"),
    )
    out = []
    for (instrument, item, role), rows in judge.groupby(["instrument", "item", "role"]):
        reasons = rows["not_assessable_reason"].dropna().value_counts().to_dict()
        out.append({
            "instrument": instrument,
            "item": item,
            "role": role,
            "n": len(rows),
            "scored_rate": round(float((rows["outcome"] == "scored").mean()), 4),
            "not_assessable_rate": round(float((rows["outcome"] == "not_assessable").mean()), 4),
            "error_rate": round(float((rows["outcome"] == "error").mean()), 4),
            "not_assessable_reasons": reasons,
        })
    return out


def paired_madrs_comparison(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare paired MADRS ratings; neither rater is a reference standard."""
    judge = frame[(frame["rater"] == JUDGE) & (frame["instrument"] == "madrs")]
    bert = frame[frame["rater"] == MADRS_BERT]
    if bert.empty:
        return []
    merged = judge.merge(bert, on=["session_id", "item"], suffixes=("_judge", "_bert"))
    out = []
    for item, rows in [("all", merged), *merged.groupby("item")]:
        both = rows[(rows["outcome_judge"] == "scored") & (rows["outcome_bert"] == "scored")]
        diff = (both["score_judge"].astype(float) - both["score_bert"].astype(float)).abs()
        out.append({
            "item": item,
            "n_paired_sessions": int(rows["session_id"].nunique()),
            "n_item_pairs": len(rows),
            "both_scored": len(both),
            "judge_only_scored": int(((rows["outcome_judge"] == "scored") & (rows["outcome_bert"] != "scored")).sum()),
            "bert_only_scored": int(((rows["outcome_judge"] != "scored") & (rows["outcome_bert"] == "scored")).sum()),
            "spearman": _round(spearman(both["score_judge"].astype(float).tolist(),
                                        both["score_bert"].astype(float).tolist())),
            "mean_abs_difference": _round(float(diff.mean())) if len(both) else None,
            "within_1_point_rate": _rate(diff <= 1) if len(both) else None,
        })
    return out


def evaluate(frame: pd.DataFrame, *, seed: int) -> dict[str, Any]:
    return {
        "dose_response": dose_response(frame, seed=seed),
        "specificity": specificity(frame),
        "null_controls": null_controls(frame),
        "grounding": grounding(frame),
        "assessability": assessability(frame),
        "madrs_bert_comparison": paired_madrs_comparison(frame),
    }
