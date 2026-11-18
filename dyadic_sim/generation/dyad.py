import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from dyadic_sim.generation import turn_manager
from dyadic_sim.generation.agents.agent_factory import build_agent, build_recorded_agent
from dyadic_sim.generation.agents.base_agent import BaseAgent
from dyadic_sim.generation.opening import opening_utterance
from dyadic_sim.generation.priors.patient_prior import PatientPrior, build_patient_prior
from dyadic_sim.generation.priors.therapist_prior import (
    TherapistPrior,
    build_therapist_prior,
)
from dyadic_sim.generation.records import RecordError, SessionRecords
from dyadic_sim.generation.session import (
    Session,
    check_continuable,
    new_session,
    resume_session,
)
from dyadic_sim.generation.utterance import clean_utterance

console = Console()


class Dyad:
    """
    Manages a complete dyadic simulation (agents, priors, session).

    Each agent's context on every turn is its prior plus the transcript so far;
    nothing else is carried between turns. See dyadic_sim/generation/turn_manager.py.
    """

    def __init__(
        self,
        therapist_model: str,
        patient_model: str,
        case_name: str,
        orientation: str = "psychodynamic",
        session_id: str | None = None,
        patient_id: str | None = None,
        patient_prior: PatientPrior | None = None,
        sessions_dir: Path | None = None,
    ):
        resumed = None
        self.records: SessionRecords | None = None
        if session_id:
            resumed = resume_session(session_id, sessions_dir=sessions_dir)
            record_dir = resumed.session_dir / "records"
            metadata = json.loads(resumed._metadata_path.read_text(encoding="utf-8"))
            if record_dir.exists() or "record_schema_version" in metadata:
                self.records = SessionRecords.load(resumed.session_dir)
                # Stored rendered priors replace source YAMLs, including supplied
                # graph profiles. The small prior objects only track diagnostics.
                self.records.reconcile(resumed)
                check_continuable(resumed, prior_supplied=bool(resumed.patient_prompt_source))
            else:
                # Legacy sessions remain readable and retain their original
                # continuation checks; recording begins at the next new call.
                check_continuable(resumed, prior_supplied=patient_prior is not None)

        if self.records is not None:
            self.therapist_prior = TherapistPrior(orientation=resumed.orientation)
            self.patient_prior = PatientPrior(case_name=resumed.case_name)
            therapist_model, patient_model = resumed.therapist_model, resumed.patient_model
        else:
            self.therapist_prior = build_therapist_prior(orientation)
            self.patient_prior = patient_prior or build_patient_prior(case_name)

        # Build agents
        def agent_for(model: str, role: str) -> BaseAgent:
            if self.records is not None:
                provider = self.records.manifest["agents"][role]["provider"]
                if provider != "custom":
                    return build_recorded_agent(model, role, provider)
            return build_agent(model, role)

        self.therapist_agent = agent_for(therapist_model, "therapist")
        self.patient_agent = agent_for(patient_model, "patient")

        # Session (new or resumed). A resumed record is taken as saved: its
        # opening, symptoms and version are never back-filled from the current
        # configuration.
        if resumed is not None:
            self.session = resumed
            if patient_id is not None and self.session.patient_id != patient_id:
                self.session.patient_id = patient_id
                self.session.save_metadata()
        else:
            self.session = new_session(
                therapist_model=therapist_model,
                patient_model=patient_model,
                case_name=case_name,
                orientation=orientation,
                patient_symptoms=self.patient_prior.symptoms,
                patient_symptom_levels=self.patient_prior.symptom_levels,
                patient_id=patient_id,
                conversation_language="en",
                initial_patient_prompt=opening_utterance(),
                sessions_dir=sessions_dir,
            )
            if patient_prior is not None:
                # Marks the record so a plain resume cannot rebuild it from case_name.
                self.session.patient_prompt_source = "supplied"
                self.session.save_metadata({"patient_prompt_source": "supplied"})

        if self.records is None:
            self.records = SessionRecords.create(
                self.session, {"patient": self.patient_agent, "therapist": self.therapist_agent},
                {"patient": self.patient_prior.build_system_prompt(),
                 "therapist": self.therapist_prior.build_system_prompt()},
                turn_manager.HISTORY_WINDOW,
            )
        for role, agent in (("patient", self.patient_agent), ("therapist", self.therapist_agent)):
            spec = self.records.manifest["agents"][role]
            if agent.provider != spec["provider"] or agent.model != spec["model"]:
                raise RecordError("Configured provider differs from the saved session")

    def run(self, n_turns: int = 10, max_tokens: int = 300,
            temperature: float = 0.7, seed: int | None = None,
            show_transcript: bool = False) -> Session:
        """
        Run the dyadic exchange for n_turns turns.
        """
        if type(n_turns) is not int or n_turns < 0:
            raise ValueError("n_turns must be a nonnegative integer")
        self.records.configure(max_tokens, temperature, seed)
        console.rule(f"[bold]Session: {self.session.session_id}[/bold]")
        console.print(
            f"Therapist: [cyan]{self.therapist_agent.model}[/cyan]  |  "
            f"Patient: [magenta]{self.patient_agent.model}[/magenta]  |  "
            f"Case: [yellow]{self.patient_prior.case_name}[/yellow]  |  "
            f"Orientation: [green]{self.therapist_prior.orientation}[/green]"
        )
        console.rule()

        start_turn = self.session.turn_count + 1

        for turn_num in range(start_turn, start_turn + n_turns):
            console.print(f"\n[dim]-- Turn {turn_num} --[/dim]")

            history = self.session.get_history()

            # --- Patient turn ---

            # The patient answers the opening on the first turn and the
            # therapist's latest line afterwards; both are the end of `history`.
            patient_request = self.records.render_turn("patient", history)
            patient_response = self.records.complete(self.patient_agent, turn_num, patient_request)
            patient_text_raw = patient_response.content.strip()
            patient_text = clean_utterance(patient_text_raw)

            symptom_discussion_started = self.patient_prior.check_symptom_discussion(
                patient_text=patient_text,
                current_turn=turn_num,
            )
            if symptom_discussion_started:
                console.print(
                    "[bold magenta]Patient began talking explicitly about symptoms[/bold magenta]"
                )
                self.patient_prior.symptom_discussion.started = False

            if show_transcript:
                _print_turn("Patient", patient_text, "magenta")

            # --- Therapist turn ---

            therapist_request = self.records.render_turn("therapist", history, patient_text)
            therapist_response = self.records.complete(self.therapist_agent, turn_num, therapist_request)
            therapist_text_raw = therapist_response.content.strip()
            therapist_text = clean_utterance(therapist_text_raw)

            if show_transcript:
                _print_turn("Therapist", therapist_text, "cyan")

            # --- Record turn ---

            self.session.append_turn(
                therapist_text=therapist_text,
                patient_text=patient_text,
                therapist_tokens=therapist_response.output_tokens,
                patient_tokens=patient_response.output_tokens,
                symptom_discussion_started=symptom_discussion_started,
                therapist_text_raw=(
                    therapist_text_raw if therapist_text_raw != therapist_text else None
                ),
                patient_text_raw=(
                    patient_text_raw if patient_text_raw != patient_text else None
                ),
            )

        console.rule("[bold]Session complete[/bold]")
        self.session.save_metadata()
        return self.session


def _print_turn(label: str, text: str, colour: str) -> None:
    """Render a turn in the terminal with a coloured panel."""
    console.print(
        Panel(
            Text(text),
            title=f"[bold {colour}]{label}[/bold {colour}]",
            border_style=colour,
            padding=(0, 1),
        )
    )
