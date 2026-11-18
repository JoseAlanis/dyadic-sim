"""Evaluate rubric-judge ratings on a stratified synthetic sample."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from dyadic_sim.cli.rubric_judge import add_judge_arguments, build_judge
from dyadic_sim.core import paths
from dyadic_sim.core.vocabulary import KEYS
from dyadic_sim.experiments.rubric_judge_eval import design, metrics, report
from dyadic_sim.scoring.rubric_judge.batch import assess_many
from dyadic_sim.scoring.rubric_judge.prompts import PROMPT_VERSION

DEFAULT_OUTPUT_DIR = Path("data/results/rubric_judge_eval")


def known_cases() -> list[str]:
    names = set()
    for directory in paths.config_dirs("priors", "patient", "cases"):
        for path in Path(directory).glob("*.yaml"):
            if not path.name.startswith("_") and "_run_" not in path.stem:
                names.add(path.stem)
    return sorted(names)


def _base_name(model: str) -> str:
    """Extract the model family without its namespace or tag."""
    return model.split("/")[-1].split(":")[0].casefold()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sessions-dir", action="append", default=None,
        help="Directory of session_* folders; repeat to combine (default: data/sessions)",
    )
    parser.add_argument("--base-case", default="no_complaint",
                        help="Patient case the symptoms were injected into (default: %(default)s)")
    parser.add_argument("--symptoms", help=f"Comma-separated subset of {','.join(KEYS)}")
    parser.add_argument("--per-cell", type=int, default=3,
                        help="Sessions per (symptom, level) cell, controls included")
    parser.add_argument("--generation-version", type=int,
                        help="Only use sessions from this generation_version (do not mix versions)")
    parser.add_argument("--sample-seed", type=int, default=20261111, help="Session sampling, bootstrap and audit seed")
    parser.add_argument("--madrs-bert-dir",
                        help="evaluate-session-symptoms output dir (<dir>/<session_id>/symptom_scores.json)")
    parser.add_argument("--audit-size", type=int, default=40)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--experiment-name", default="pilot")
    parser.add_argument("--overwrite", action="store_true", help="Ignore cached judge ratings")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected sample and exit")
    add_judge_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    roots = [Path(p) for p in (args.sessions_dir or [paths.SESSIONS])]
    symptoms = [s.strip() for s in args.symptoms.split(",")] if args.symptoms else None
    if symptoms and (unknown := sorted(set(symptoms) - set(KEYS))):
        print(f"Unknown symptoms: {unknown}", file=sys.stderr)
        return 2

    conditions = design.discover(roots, known_cases())
    sample = design.select(
        conditions, base_case=args.base_case, per_cell=args.per_cell, seed=args.sample_seed,
        symptoms=symptoms, generation_version=args.generation_version,
    )
    cells = Counter((c.injected_symptom, c.level) for c in sample)
    print(f"Selected {len(sample)} of {len(conditions)} sessions:")
    for (symptom, level), count in sorted(cells.items()):
        print(f"  {symptom:32s} level {level}: {count}")
    versions = Counter(c.generation_version for c in sample)
    if len(versions) > 1:
        print(f"WARNING: sample mixes generation versions {dict(versions)}; "
              "pass --generation-version to compare like with like.", file=sys.stderr)
    if args.dry_run or not sample:
        return 0 if sample else 1

    output_dir = Path(args.output_dir) / args.experiment_name
    judge = build_judge(args)
    results, failures = assess_many(
        judge, [c.session_dir for c in sample], output_dir / "sessions", overwrite=args.overwrite
    )
    by_id = {c.session_id: c for c in sample}

    rows = []
    for result in results:
        rows += metrics.judge_rows(result, by_id[result["session_id"]])
    bert_sessions = 0
    if args.madrs_bert_dir:
        for condition in sample:
            path = Path(args.madrs_bert_dir) / condition.session_id / "symptom_scores.json"
            if path.exists():
                rows += metrics.bert_rows(json.loads(path.read_text(encoding="utf-8")), condition)
                bert_sessions += 1
    frame = metrics.long_table(rows)
    results_metrics = metrics.evaluate(frame, seed=args.sample_seed)

    provenance = judge.provenance()
    generators = {str(c.patient_model) for c in sample} | {str(c.therapist_model) for c in sample}
    same_family = sorted(g for g in generators if _base_name(g) == _base_name(judge.backend.model))
    if same_family:
        print(f"WARNING: judge model {judge.backend.model!r} matches generator model(s) {same_family}; "
              "use a different model family to reduce evaluation bias.", file=sys.stderr)
    run_info = {
        "base_case": args.base_case,
        "seed": args.sample_seed,
        "per_cell": args.per_cell,
        "n_sessions": len(results),
        "failed_sessions": failures,
        "cells": {f"{s}@{lvl}": n for (s, lvl), n in sorted(cells.items())},
        "generation_versions": {str(k): v for k, v in versions.items()},
        "patient_models": sorted({str(c.patient_model) for c in sample}),
        "therapist_models": sorted({str(c.therapist_model) for c in sample}),
        "judge_matches_generator_model": same_family,
        "judge_model": provenance["model"],
        "judge_config": provenance["judge_config"],
        "prompt_version": PROMPT_VERSION,
        "prompt_fingerprint": provenance["prompt_fingerprint"],
        "madrs_bert_sessions": bert_sessions,
        "sessions": [c.to_dict() for c in sample],
    }
    audit = report.evidence_audit_sample(results, n=args.audit_size, seed=args.sample_seed)
    path = report.write_report(output_dir, frame=frame, metrics=results_metrics,
                               run_info=run_info, audit=audit)
    print(f"Report: {path}")
    return 1 if failures and not results else 0


if __name__ == "__main__":
    raise SystemExit(main())
