"""Render evaluation results as JSON, CSV and a short Markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

DISCLAIMER = (
    "Synthetic-data evaluation. 'Level' is the PHQ-9-style frequency anchor the "
    "patient model was instructed to portray (experimental ground truth), not a "
    "clinical rating. No result here establishes clinical validity."
)


def _table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join("" if row.get(c) is None else str(row.get(c)) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def evidence_audit_sample(
    results: list[dict[str, Any]], *, n: int, seed: int
) -> pd.DataFrame:
    """Sample scored quotations for manual review of their relevance."""
    rows = []
    for result in results:
        for instrument_key, instrument in result["instruments"].items():
            for item_key, item in instrument["items"].items():
                if item["outcome"] == "scored" and item.get("quotes"):
                    rows.append({
                        "session_id": result["session_id"],
                        "instrument": instrument_key,
                        "item": item_key,
                        "evidence_status": item["evidence_status"],
                        "score": item["score"],
                        "quotes": " | ".join(item["quotes"]),
                        "all_quotes_grounded": item.get("all_quotes_grounded"),
                        "rationale": item.get("rationale"),
                        "reviewer_supports_item": "",
                        "reviewer_note": "",
                    })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sample(n=min(n, len(frame)), random_state=seed).sort_values(
        ["session_id", "instrument", "item"]
    )


def write_report(
    output_dir: Path,
    *,
    frame: pd.DataFrame,
    metrics: dict[str, Any],
    run_info: dict[str, Any],
    audit: pd.DataFrame,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "items_long.csv", index=False)
    if not audit.empty:
        audit.to_csv(output_dir / "evidence_audit_sample.csv", index=False)
    summary = {"disclaimer": DISCLAIMER, "run": run_info, "metrics": metrics}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )

    dose_rows = []
    for entry in metrics["dose_response"]:
        means = ", ".join(
            f"L{c['level']}: {c['mean_score']} ({c['n_scored']}/{c['n_sessions']})" for c in entry["levels"]
        )
        reported = ", ".join(
            f"L{c['level']}: {c['reported_rate']}" for c in entry["levels"] if c["reported_rate"] is not None
        )
        dose_rows.append({**entry, "mean score (scored/n) by level": means, "reported rate by level": reported,
                          "rho [95% CI]": f"{entry['spearman_level_score']} {entry['spearman_ci95']}"})

    lines = [
        "# Rubric judge: synthetic evaluation",
        "",
        f"> {DISCLAIMER}",
        "",
        (f"- Judge model: `{run_info['judge_model'].get('model')}` "
         f"({run_info['judge_model'].get('provider')}, digest {str(run_info['judge_model'].get('model_digest'))[:12]})"),
        f"- Prompt: {run_info['prompt_version']} / {run_info['prompt_fingerprint']}",
        f"- Sessions: {run_info['n_sessions']} (base case `{run_info['base_case']}`, seed {run_info['seed']})",
        f"- Generator model(s): {', '.join(run_info['patient_models'])}",
        f"- MADRS-BERT outputs paired: {run_info['madrs_bert_sessions']}",
        "",
        "## Dose-response (target items)",
        "",
        _table(dose_rows, ["injected_symptom", "rater", "item", "mean score (scored/n) by level",
                           "reported rate by level", "rho [95% CI]", "means_non_decreasing"]),
        "## Specificity (off-target items in single-symptom sessions)",
        "",
        _table(metrics["specificity"], ["rater", "injected_symptom", "n_sessions", "off_target_elevated_rate",
                                         "control_elevated_rate_same_items", "difference",
                                         "off_target_elevated_rate_among_scored",
                                         "elevated_with_all_quotes_grounded", "off_target_elevated_items"]),
        "## Null controls (nothing injected)",
        "",
        _table(metrics["null_controls"], ["rater", "instrument", "n_sessions", "item_elevated_rate_all_items",
                                           "sessions_with_any_elevated_item", "evidence_status_rates",
                                           "elevated_items_without_grounded_quotes", "elevated_items"]),
        "## Evidence grounding (judge quotations found verbatim in patient speech)",
        "",
        _table(metrics["grounding"], ["group", "items_with_quotes", "quotes", "quote_grounded_rate",
                                       "items_all_quotes_grounded_rate"]),
        ("Whether a grounded quote actually *supports* its item is not checked automatically; "
         "see `evidence_audit_sample.csv` for a seeded sample to review by hand."),
        "",
        "## Assessability (judge)",
        "",
        _table([r for r in metrics["assessability"] if r["role"] != "off_target"],
               ["instrument", "item", "role", "n", "scored_rate", "not_assessable_rate", "error_rate",
                "not_assessable_reasons"]),
        "Off-target rows are in `summary.json`.",
        "",
        "## MADRS-BERT vs judge (same sessions, MADRS items)",
        "",
        _table(metrics["madrs_bert_comparison"], ["item", "n_paired_sessions", "both_scored",
                                                   "judge_only_scored", "bert_only_scored", "spearman",
                                                   "mean_abs_difference", "within_1_point_rate"]),
        "Neither rater is a reference standard; agreement is not accuracy.",
        "",
    ]
    report = output_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
