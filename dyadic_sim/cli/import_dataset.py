"""Import official external therapy releases into native session directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dyadic_sim.importers import ADAPTERS
from dyadic_sim.importers.common import DatasetError
from dyadic_sim.importers.runner import import_dataset, write_import


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(ADAPTERS))
    parser.add_argument("--input", required=True, type=Path, help="Release file or containing directory")
    parser.add_argument("--output", type=Path, help="New directory for imported sessions")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--skip-invalid", action="store_true", help="Skip entire invalid sessions and report each one")
    parser.add_argument("--source-revision", help="Optional public release revision or commit hash")
    args = parser.parse_args(argv)
    if not args.validate_only and args.output is None:
        parser.error("--output is required unless --validate-only is set")
    try:
        result = import_dataset(args.dataset, args.input, skip_invalid=args.skip_invalid,
                                source_revision=args.source_revision)
        # Never print transcript contents, source IDs or input/output paths.
        print(json.dumps(result.summary, sort_keys=True))
        if result.summary["issues"] and not args.skip_invalid:
            return 1
        if not args.validate_only:
            write_import(result, args.output)
        return 0 if result.sessions else 1
    except DatasetError as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
    except OSError:
        print("Import failed: cannot read source or write output; check permissions and locations", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
