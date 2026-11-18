"""Map injected symptoms to rubric items and sample synthetic sessions."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dyadic_sim.core.vocabulary import KEYS as PHQ_KEYS
from dyadic_sim.scoring.config import FREQUENCY_VALUES

NO_INJECTION = "none"


@dataclass(frozen=True)
class Target:
    instrument: str
    item: str
    quality: str  # close / partial / approximate


# Map injected symptoms to target items and mapping quality.
PHQ_TARGETS: dict[str, tuple[Target, ...]] = {
    "lack_of_pleasure": (Target("madrs", "inability_to_feel", "approximate"),),
    "depressed_mood": (Target("madrs", "reported_sadness", "close"),),
    "sleep_problems": (Target("madrs", "reduced_sleep", "partial"),),
    "low_energy": (Target("madrs", "lassitude", "approximate"),),
    "appetite_changes": (Target("madrs", "reduced_appetite", "partial"),),
    "feelings_of_failure_or_guilt": (Target("madrs", "pessimistic_thoughts", "approximate"),),
    "concentration_problems": (Target("madrs", "concentration_difficulties", "close"),),
    # GAD-7 covers agitation only.
    "psychomotor_changes": (Target("gad7", "restlessness", "partial"),),
    "thoughts_of_death_or_self_harm": (Target("madrs", "suicidal_thoughts", "close"),),
}


@dataclass
class SessionCondition:
    session_id: str
    session_dir: Path
    case_name: str
    base_case: str | None
    injected: dict[str, int] = field(default_factory=dict)
    """PHQ key -> frequency value (1-3) for every symptom above "not at all"."""
    generation_version: int | None = None
    patient_model: str | None = None
    therapist_model: str | None = None

    @property
    def injected_symptom(self) -> str:
        """The single injected symptom, ``none``, or ``multiple``."""
        if not self.injected:
            return NO_INJECTION
        if len(self.injected) == 1:
            return next(iter(self.injected))
        return "multiple"

    @property
    def level(self) -> int:
        """Injected frequency value of the single symptom (0 for controls)."""
        return max(self.injected.values(), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "case_name": self.case_name,
            "base_case": self.base_case,
            "injected_symptom": self.injected_symptom,
            "level": self.level,
            "generation_version": self.generation_version,
            "patient_model": self.patient_model,
        }


_SUFFIX = re.compile(r"_(no_symptoms|" + "|".join(PHQ_KEYS) + r")_run_\d+$")


def base_case_of(case_name: str, known_cases: list[str]) -> str | None:
    """Extract the base case from a generated condition name."""
    if case_name in known_cases:
        return case_name
    stem = _SUFFIX.sub("", case_name)
    if stem == case_name:
        return None
    for case in sorted(known_cases, key=len, reverse=True):
        if stem == case or stem.endswith("_" + case):
            return case
    return None


def parse_condition(
    session_dir: Path, metadata: dict[str, Any], known_cases: list[str]
) -> SessionCondition:
    levels = metadata.get("patient_symptom_levels") or {}
    injected = {}
    for key, value in levels.items():
        numeric = FREQUENCY_VALUES.get(str(value).strip().casefold())
        if numeric:
            injected[str(key)] = numeric
    case_name = str(metadata.get("case_name") or "")
    return SessionCondition(
        session_id=str(metadata.get("session_id") or session_dir.name),
        session_dir=session_dir,
        case_name=case_name,
        base_case=base_case_of(case_name, known_cases),
        injected=injected,
        generation_version=metadata.get("generation_version"),
        patient_model=metadata.get("patient_model"),
        therapist_model=metadata.get("therapist_model"),
    )


def discover(session_roots: list[Path], known_cases: list[str]) -> list[SessionCondition]:
    found = []
    for root in session_roots:
        for session_dir in sorted(Path(root).glob("session_*")):
            meta_path = session_dir / "metadata.json"
            if not (session_dir / "transcript.jsonl").exists() or not meta_path.exists():
                continue
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            found.append(parse_condition(session_dir, metadata, known_cases))
    return found


def select(
    conditions: list[SessionCondition],
    *,
    base_case: str,
    per_cell: int,
    seed: int,
    symptoms: list[str] | None = None,
    generation_version: int | None = None,
) -> list[SessionCondition]:
    """Sample each symptom-level cell and controls, excluding mixed injections."""
    cells: dict[tuple[str, int], list[SessionCondition]] = defaultdict(list)
    for condition in conditions:
        if condition.base_case != base_case:
            continue
        if generation_version is not None and condition.generation_version != generation_version:
            continue
        symptom = condition.injected_symptom
        if symptom == "multiple":
            continue
        if symptoms is not None and symptom not in (*symptoms, NO_INJECTION):
            continue
        cells[(symptom, condition.level)].append(condition)
    rng = random.Random(seed)
    chosen = []
    for cell in sorted(cells):
        members = sorted(cells[cell], key=lambda c: c.session_id)
        rng.shuffle(members)
        chosen.extend(sorted(members[:per_cell], key=lambda c: c.session_id))
    return chosen
