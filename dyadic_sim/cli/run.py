"""
run.py: dyadic-sim entry point

Usage:
  uv run python run.py --therapist llama3.1 --patient llama3.1 --case afraid_of_dogs
  uv run python run.py --therapist mistral-nemo --patient llama3.1 --case only_love_can_save_me --turns 20
  uv run python run.py --resume data/sessions/session_20260101_120000_abc123 --additional-turns 10
  uv run python run.py --list-cases
  uv run python run.py --list-orientations
"""

import argparse
import sys
from pathlib import Path

import torch

print("CUDA available:", torch.cuda.is_available())
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Torch CUDA version:", torch.version.cuda)


from dyadic_sim.core import paths

paths.load_env()

from dyadic_sim.generation.dyad import Dyad
from dyadic_sim.generation.priors.loader import list_cases, list_orientations
from dyadic_sim.generation.records import RecordError
from dyadic_sim.generation.session import IncompatibleSessionError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="dyadic-sim: run a therapist-patient agent simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Main mode
    parser.add_argument("--therapist", type=str, help="Therapist model name (e.g. llama3.1)")
    parser.add_argument("--patient", type=str, help="Patient model name (e.g. llama3.1)")
    parser.add_argument("--case", type=str, default="afraid_of_dogs", help="Patient case name")
    parser.add_argument(
        "--patient-id",
        type=str,
        default=None,
        help="Optional synthetic patient identifier saved in session metadata",
    )
    parser.add_argument(
        "--orientation",
        type=str,
        default="cbt",
        choices=["cbt"],
        help="Therapist orientation variant",
    )
    parser.add_argument("--turns", type=int, default=10, help="Number of turns to run")
    parser.add_argument("--max-tokens", type=int, default=300, help="Max tokens per response")

    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--show-transcript", action="store_true", help="Print generated speech")
    parser.add_argument("--seed", type=int, help="Optional seed (OpenAI/Ollama only)")
    parser.add_argument("--output-dir", type=Path, default=Path("data/sessions"),
                        help="Session parent directory (default: data/sessions)")

    # Resume mode
    parser.add_argument("--resume", type=str, help="Resume a session by its directory path")
    parser.add_argument(
        "--additional-turns",
        type=int,
        default=10,
        help="How many additional turns to run when resuming",
    )

    # Info modes
    parser.add_argument("--list-cases", action="store_true", help="List available patient cases")
    parser.add_argument(
        "--list-orientations", action="store_true", help="List available therapist orientations"
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # -- Info modes ----------------------------------------------------------

    if args.list_cases:
        cases = list_cases()
        print("\nAvailable patient cases:")
        for c in sorted(cases):
            print(f"  {c}")
        print()
        return

    if args.list_orientations:
        orientations = list_orientations()
        print("\nAvailable therapist orientations:")
        for o in sorted(orientations):
            print(f"  {o}")
        print()
        return

    # -- Resume mode ---------------------------------------------------------

    if args.resume:
        session_id = args.resume.rstrip("/").split("/")[-1]
        print(f"\nResuming session: {session_id}")

        # Load metadata to recover model names
        import json
        meta_path = Path(args.resume) / "metadata.json"
        if not meta_path.exists():
            print("Error: session metadata.json not found")
            sys.exit(1)
        with open(meta_path) as f:
            meta = json.load(f)

        try:
            dyad = Dyad(
                therapist_model=meta["therapist_model"],
                patient_model=meta["patient_model"],
                case_name=meta["case_name"],
                orientation=meta.get("orientation", "psychodynamic"),
                session_id=session_id,
                patient_id=args.patient_id,
                sessions_dir=Path(args.resume).parent,
            )
        except (IncompatibleSessionError, RecordError) as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        dyad.run(n_turns=args.additional_turns, max_tokens=args.max_tokens,
                 temperature=args.temperature, seed=args.seed, show_transcript=args.show_transcript)
        return

    # -- Standard session ----------------------------------------------------

    therapist = args.therapist
    patient = args.patient

    if not therapist or not patient:
        print(
            "\nError: --therapist and --patient are required.\n"
            "Example: uv run python run.py --therapist llama3.1 --patient llama3.1\n"
            "\nFor a list of available models, check config/models.yaml\n"
            "For available cases:       uv run python run.py --list-cases\n"
            "For available orientations: uv run python run.py --list-orientations\n"
        )
        sys.exit(1)

    dyad = Dyad(
        therapist_model=therapist,
        patient_model=patient,
        case_name=args.case,
        orientation=args.orientation,
        patient_id=args.patient_id,
        sessions_dir=args.output_dir,
    )

    session = dyad.run(n_turns=args.turns, max_tokens=args.max_tokens,
                       temperature=args.temperature, seed=args.seed, show_transcript=args.show_transcript)

    print(f"\nSession saved: {session.session_id} ({session.turn_count} turns)")
    print()


if __name__ == "__main__":
    main()
