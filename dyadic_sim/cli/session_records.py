"""Inspect, replay, or verify a recorded session without changing its files."""

import argparse
import json

from dyadic_sim.generation.records import RecordError, SessionRecords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", help="Directory containing metadata.json and records/")
    parser.add_argument("--mode", choices=("inspect", "replay", "verify"), default="inspect")
    args = parser.parse_args()
    try:
        records = SessionRecords.load(args.session_dir)
        if args.mode == "inspect":
            # Explicit inspection includes transcript content; routine status
            # output and verification reports contain only identifiers/counts.
            result = {"manifest": records.manifest,
                      "calls": [{**call, "request": records.request(call)} for call in records.calls]}
        elif args.mode == "replay":
            result = records.replay()
        else:
            from dyadic_sim.core import paths
            from dyadic_sim.generation.agents.agent_factory import build_recorded_agent
            paths.load_env()
            result = records.verify(build_recorded_agent)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.mode == "verify" and any(not item["matches"] for item in result):
            raise SystemExit(1)
    except (RecordError, OSError, ValueError) as exc:
        parser.exit(2, f"Session records error: {exc}\n")


if __name__ == "__main__":
    main()
