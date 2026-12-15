"""Describe imported or generated transcripts using the same text metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dyadic_sim.analysis.dialogue_metrics import METRICS_VERSION, analyze_session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--session-path", type=Path)
    source.add_argument("--sessions-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSON result file")
    args = parser.parse_args(argv)
    try:
        if args.session_path:
            sessions = [args.session_path]
        elif args.sessions_dir.is_dir():
            sessions = sorted(path for path in args.sessions_dir.iterdir() if path.is_dir())
        else:
            raise ValueError("Missing sessions directory")
        if not sessions:
            raise ValueError("No sessions found")
        if args.output.exists():
            raise ValueError("Result file already exists; choose a new output file")
        results = [analyze_session(path) for path in sessions]
        payload = {"metrics_version": METRICS_VERSION, "sessions": results,
                   "synthetic_only_metrics": "not_calculated"}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"Analyzed {len(results)} sessions; results retain source dataset labels.")
        return 0
    except (OSError, ValueError):
        # Parser exceptions can include transcript contents and local paths.
        print("Analysis failed: check session format, input locations and a new output filename", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
