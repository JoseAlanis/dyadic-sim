"""Rate saved sessions against MADRS, GAD-7 and OASIS rubrics."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dyadic_sim.scoring.rubric_judge.assessor import RubricJudge, RubricJudgeConfig
from dyadic_sim.scoring.rubric_judge.backends import (
    PROVIDERS,
    BackendConfig,
    build_backend,
)
from dyadic_sim.scoring.rubric_judge.batch import assess_many
from dyadic_sim.scoring.rubric_judge.outputs import write_item_csv
from dyadic_sim.scoring.rubric_judge.rubrics import RUBRICS

DEFAULT_OUTPUT_DIR = Path("data/results/rubric_judge")
DEFAULT_MODEL = "qwen2.5:14b"


def add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    """Model and judge options shared with `evaluate-rubric-judge`."""
    group = parser.add_argument_group("judge")
    group.add_argument(
        "--model",
        help=(
            f"Judge model (default: $RUBRIC_JUDGE_MODEL or {DEFAULT_MODEL}). Prefer a model "
            "family different from the one that generated the sessions."
        ),
    )
    group.add_argument(
        "--provider",
        choices=PROVIDERS,
        help=(
            "ollama (local), openai or anthropic (paid; needs an API key in .env). "
            "Default: $RUBRIC_JUDGE_PROVIDER or ollama"
        ),
    )
    group.add_argument("--base-url", help="Override the endpoint (Ollama root or OpenAI-compatible URL)")
    group.add_argument("--temperature", type=float, default=0.0)
    group.add_argument("--seed", type=int, default=1234, help="Sampling seed passed to the model")
    group.add_argument("--max-tokens", type=int, default=600)
    group.add_argument(
        "--instruments",
        default=",".join(RUBRICS),
        help=f"Comma-separated subset of {','.join(RUBRICS)}",
    )
    group.add_argument(
        "--context-mode",
        choices=["with_therapist", "patient_only"],
        default="with_therapist",
        help="Show therapist lines as context (default) or patient lines only",
    )
    group.add_argument("--max-attempts", type=int, default=3)


def build_judge(args: argparse.Namespace) -> RubricJudge:
    from dyadic_sim.core import paths

    # Environment defaults are read only after <root>/.env is loaded.
    paths.load_env()
    args.model = args.model or os.getenv("RUBRIC_JUDGE_MODEL") or DEFAULT_MODEL
    args.provider = args.provider or os.getenv("RUBRIC_JUDGE_PROVIDER") or "ollama"
    instruments = tuple(s.strip() for s in args.instruments.split(",") if s.strip())
    backend = build_backend(
        BackendConfig(
            model=args.model,
            provider=args.provider,
            base_url=args.base_url,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
    )
    config = RubricJudgeConfig(
        instruments=instruments,
        context_mode=args.context_mode,
        max_attempts=args.max_attempts,
    )
    return RubricJudge(backend, config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--session-path", help="One session directory or transcript.jsonl")
    source.add_argument("--sessions-dir", help="Directory whose session_* children are rated")
    parser.add_argument("--limit", type=int, help="Rate at most this many sessions (sorted by name)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--experiment-name", default="default")
    parser.add_argument("--overwrite", action="store_true", help="Ignore cached results")
    add_judge_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.session_path:
        sessions = [Path(args.session_path)]
        if sessions[0].is_file():
            sessions = [sessions[0].parent]
    else:
        sessions = sorted(p for p in Path(args.sessions_dir).glob("session_*") if p.is_dir())
        if args.limit:
            sessions = sessions[: args.limit]
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        return 1

    judge = build_judge(args)
    output_root = Path(args.output_dir) / args.experiment_name
    results, failures = assess_many(judge, sessions, output_root, overwrite=args.overwrite)
    if results:
        csv_path = write_item_csv(results, output_root / "items.csv")
        print(f"Rated {len(results)} session(s); items: {csv_path}")
    for session, error in failures:
        print(f"FAILED {session}: {error}", file=sys.stderr)
    return 1 if failures and not results else 0


if __name__ == "__main__":
    raise SystemExit(main())
