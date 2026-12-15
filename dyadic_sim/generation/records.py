"""Versioned call journal: exact requests, offline replay, and durable recovery.

The manifest stores rendered system prompts once. Each call stores its ordered
message history and a prompt reference; ``request()`` expands that reference to
exactly the provider payload. Pending requests are durable before sending and
responses are durable before the next call or transcript update.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from dyadic_sim.generation.agents.base_agent import (
    AgentResponse,
    BaseAgent,
    Message,
    render_request,
)
from dyadic_sim.generation.record_io import (
    RecordError,
    atomic_json,
    validate_no_credentials,
)
from dyadic_sim.generation.turn_manager import recorded_messages
from dyadic_sim.generation.utterance import GENERATION_VERSION, clean_utterance

if TYPE_CHECKING:
    from collections.abc import Callable

    from dyadic_sim.generation.session import Session

SCHEMA_VERSION = 1
ROLES = ("patient", "therapist")


def digest(value: object) -> str:
    """Hash canonical UTF-8 JSON, including message ordering and whitespace."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate keys instead of silently choosing an audit value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise RecordError("Duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise RecordError("Non-finite JSON value")


def _loads(text: str) -> dict:
    return json.loads(text, object_pairs_hook=_json_object, parse_constant=_invalid_constant)


def _read(path: Path) -> dict:
    try:
        value = _loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecordError(f"Cannot read {path.name}") from exc
    if not isinstance(value, dict):
        raise RecordError(f"Expected an object in {path.name}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordError(message)


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def validate_request(request: dict, provider: str) -> None:
    """Validate the supported provider payload, rejecting transport options."""
    _require(provider in {"openai", "ollama", "anthropic", "custom"}, "Unsupported provider")
    fields = {"model", "messages", "max_tokens", "temperature"}
    if provider == "anthropic":
        fields.add("system")
    _require(set(request) in (fields, fields | {"seed"}) and
             (provider != "anthropic" or "seed" not in request), "Unsupported request fields")
    _require(isinstance(request["model"], str) and bool(request["model"]), "Missing model")
    _require(type(request["max_tokens"]) is int and request["max_tokens"] > 0, "Invalid max_tokens")
    temperature = request["temperature"]
    _require(type(temperature) in (float, int) and math.isfinite(temperature)
             and temperature >= 0, "Invalid temperature")
    if "seed" in request:
        _require(type(request["seed"]) is int, "Invalid seed")
    messages = request["messages"]
    _require(isinstance(messages, list) and bool(messages), "Missing messages")
    for message in messages:
        _require(isinstance(message, dict) and set(message) == {"role", "content"}, "Invalid message")
        _require(message["role"] in {"system", "user", "assistant"}
                 and isinstance(message["content"], str), "Invalid message role or content")
    if provider == "anthropic":
        _require(isinstance(request["system"], str), "Invalid system prompt")
        _require(all(m["role"] != "system" for m in messages), "Unexpected system message")
    else:
        _require(messages[0]["role"] == "system", "Missing system message")
    validate_no_credentials(request)


class SessionRecords:
    """A single writer's journal, stored inside the existing session directory.

    Call files are individually replaced atomically. A request with no response
    is pending; no error text, SDK objects, endpoints, or environment is saved.
    Use one process per session (concurrent writers are not supported).
    """

    def __init__(self, directory: Path, manifest: dict, calls: list[dict]):
        self.directory = directory
        self.manifest = manifest
        self.calls = calls

    @classmethod
    def create(cls, session: Session, agents: dict[str, BaseAgent], prompts: dict[str, str],
               history_window: int | None) -> SessionRecords:
        """Snapshot the rendered priors and portable session identity once."""
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "generation_version": session.generation_version,
            "session_id": session.session_id,
            "opening": session.initial_patient_prompt,
            "session_metadata": {key: getattr(session, key) for key in (
                "case_name", "orientation", "patient_id", "conversation_language",
                "patient_symptoms", "patient_symptom_levels", "patient_prompt_source", "created_at",
            )},
            "history_window": history_window,
            "start_turn": session.turn_count + 1,
            "baseline_history": session.get_history(),
            "agents": {role: {"model": agents[role].model, "provider": agents[role].provider,
                              "system_prompt": prompts[role], "prompt_sha256": digest(prompts[role])}
                       for role in ROLES},
            "parameters": None,
            "call_count": 0,
        }
        validate_no_credentials(manifest)
        directory = session.session_dir / "records"
        _require(not directory.exists(), "A record directory already exists")
        atomic_json(directory / "manifest.json", manifest)
        session.save_metadata({"record_schema_version": SCHEMA_VERSION})
        return cls.load(session.session_dir)

    @classmethod
    def load(cls, session_dir: str | Path) -> SessionRecords:
        """Load read-only and fail closed on gaps, bad versions, or corruption."""
        directory = Path(session_dir) / "records"
        manifest = _read(directory / "manifest.json")
        try:
            _require(set(manifest) == {"schema_version", "generation_version", "session_id", "opening", "session_metadata",
                                      "history_window", "start_turn", "baseline_history", "agents", "parameters", "call_count"}, "Invalid manifest fields")
            _require(type(manifest["schema_version"]) is int and manifest["schema_version"] == SCHEMA_VERSION,
                     "Unsupported record schema version")
            _require(manifest["generation_version"] == GENERATION_VERSION,
                     "Unsupported generation version for record replay")
            _require(isinstance(manifest["session_id"], str) and bool(manifest["session_id"]), "Missing session identity")
            _require(isinstance(manifest["opening"], str) and bool(manifest["opening"]), "Missing opening")
            _require(type(manifest["start_turn"]) is int and manifest["start_turn"] > 0, "Invalid start turn")
            baseline = manifest["baseline_history"]
            _require(isinstance(baseline, list) and len(baseline) == manifest["start_turn"] - 1
                     and all(isinstance(pair, list) and len(pair) == 2
                             and all(isinstance(text, str) for text in pair) for pair in baseline),
                     "Invalid baseline history")
            metadata = manifest["session_metadata"]
            _require(isinstance(metadata, dict) and set(metadata) == {
                "case_name", "orientation", "patient_id", "conversation_language",
                "patient_symptoms", "patient_symptom_levels", "patient_prompt_source", "created_at",
            }, "Invalid session metadata")
            _require(all(isinstance(metadata[key], str) for key in (
                "case_name", "orientation", "conversation_language", "patient_symptoms", "created_at")),
                "Invalid session metadata values")
            _require(isinstance(metadata["patient_symptom_levels"], dict)
                     and all(isinstance(k, str) and isinstance(v, str)
                             for k, v in metadata["patient_symptom_levels"].items()), "Invalid symptom metadata")
            _require(all(metadata[key] is None or isinstance(metadata[key], str)
                         for key in ("patient_id", "patient_prompt_source")), "Invalid optional metadata")
            window = manifest["history_window"]
            _require(window is None or type(window) is int and window > 0, "Invalid history window")
            _require(set(manifest["agents"]) == set(ROLES), "Missing agents")
            for spec in manifest["agents"].values():
                _require(set(spec) == {"model", "provider", "system_prompt", "prompt_sha256"}, "Invalid agent fields")
                _require(all(isinstance(spec[k], str) and spec[k] for k in spec), "Invalid agent specification")
                _require(spec["provider"] in {"openai", "ollama", "anthropic", "custom"}, "Unsupported provider")
                _require(spec["prompt_sha256"] == digest(spec["system_prompt"]), "Prompt hash mismatch")
            parameters = manifest["parameters"]
            if parameters is not None:
                for spec in manifest["agents"].values():
                    request = render_request(spec["model"], spec["provider"], spec["system_prompt"],
                                             [Message("user", manifest["opening"])],
                                             parameters["max_tokens"], parameters["temperature"])
                    if parameters.get("seed") is not None:
                        request["seed"] = parameters["seed"]
                    _require(set(parameters) == {"max_tokens", "temperature", "seed"}, "Invalid parameters")
                    validate_request(request, spec["provider"])
            validate_no_credentials(manifest)
            journal = cls(directory, manifest, [])
            for index, path in enumerate(sorted(directory.glob("call_*.json"))):
                _require(path.name == f"call_{index + 1:06d}.json", "Missing or unordered call record")
                call = _read(path)
                journal._validate_call(call, index)
                journal.calls.append(call)
            count = manifest["call_count"]
            _require(type(count) is int and 0 <= count <= len(journal.calls) <= count + 1,
                     "Journal call count differs from durable manifest")
            _require(not journal.calls or parameters is not None, "Missing generation parameters")
            journal._validate_session_files()
            return journal
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise RecordError("Malformed session records") from exc

    def _validate_session_files(self) -> None:
        """Cross-check the audit journal against metadata and the derived transcript.

        A missing transcript suffix is recoverable; contradictory rows are not.
        This read-only check also protects offline inspection from silent gaps.
        """
        metadata = _read(self.directory.parent / "metadata.json")
        _require(metadata["session_id"] == self.manifest["session_id"]
                 and metadata["initial_patient_prompt"] == self.manifest["opening"]
                 and metadata["generation_version"] == self.manifest["generation_version"],
                 "Session metadata differs from recorded identity or opening")
        _require(metadata.get("record_schema_version", SCHEMA_VERSION) == SCHEMA_VERSION,
                 "Metadata record schema differs from journal")
        # Patient IDs and source labels may be annotated by existing runners.
        # Stimulus metadata must stay consistent with the original snapshot.
        for key in ("case_name", "orientation", "conversation_language", "patient_symptoms",
                    "patient_symptom_levels", "created_at"):
            _require(metadata[key] == self.manifest["session_metadata"][key], "Session stimulus metadata changed")
        for role in ROLES:
            _require(metadata[f"{role}_model"] == self.manifest["agents"][role]["model"],
                     "Session model differs from recorded model")
        completed = [call for call in self.calls if call["response"] is not None]
        expected_count = self.manifest["start_turn"] - 1 + len(completed) // 2
        _require(type(metadata["turn_count"]) is int and 0 <= metadata["turn_count"] <= expected_count,
                 "Metadata refers to missing completed calls")
        transcript = self.directory.parent / "transcript.jsonl"
        if not transcript.exists():
            _require(not self.manifest["baseline_history"], "Missing legacy baseline transcript")
            return
        try:
            rows = [_loads(line) for line in transcript.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError) as exc:
            raise RecordError("Cannot read transcript.jsonl") from exc
        _require(len(rows) <= expected_count, "Transcript has turns without completed calls")
        expected = [tuple(pair) for pair in self.manifest["baseline_history"]]
        expected += [tuple(clean_utterance(completed[j]["response"]["content"].strip())
                           for j in (i, i + 1)) for i in range(0, len(completed) - 1, 2)]
        _require(len(rows) >= self.manifest["start_turn"] - 1, "Missing legacy baseline transcript")
        for i, row in enumerate(rows):
            _require(isinstance(row, dict) and row["turn"] == i + 1
                     and (row["patient_text"], row["therapist_text"]) == expected[i],
                     "Transcript differs from recorded responses or turn order")
            if i >= self.manifest["start_turn"] - 1:
                for offset, role in enumerate(ROLES):
                    response = completed[2 * (i - self.manifest["start_turn"] + 1) + offset]["response"]
                    _require((row.get(f"{role}_text_raw") or row[f"{role}_text"]) == response["content"].strip()
                             and row[f"{role}_model"] == self.manifest["agents"][role]["model"]
                             and row[f"{role}_tokens"] == response["output_tokens"],
                             "Transcript raw response or usage differs from journal")

    def _validate_call(self, call: dict, index: int) -> None:
        _require(set(call) == {"schema_version", "order", "turn", "role", "request", "request_sha256",
                               "response", "response_sha256", "created_at", "completed_at"}, "Invalid call fields")
        _require(type(call["schema_version"]) is int and call["schema_version"] == SCHEMA_VERSION
                 and type(call["order"]) is int and call["order"] == index + 1
                 and type(call["turn"]) is int and call["turn"] == self.manifest["start_turn"] + index // 2
                 and call["role"] == ROLES[index % 2], "Inconsistent call order")
        _require(not self.calls or self.calls[-1]["response"] is not None, "Call follows a pending request")
        request = self.request(call)
        spec = self.manifest["agents"][call["role"]]
        validate_request(request, spec["provider"])
        _require(request["model"] == spec["model"] and digest(request) == call["request_sha256"], "Request hash or model mismatch")
        params = self.manifest["parameters"]
        _require(params is not None and all(request[k] == params[k] for k in ("temperature", "max_tokens"))
                 and request.get("seed") == params["seed"], "Generation parameters mismatch")
        response = call["response"]
        _require(isinstance(call["created_at"], str), "Missing call timestamp")
        if response is None:
            _require(call["response_sha256"] is None, "Pending call has a response hash")
            _require(call["completed_at"] is None, "Pending call has a completion timestamp")
        else:
            _require(call["response_sha256"] == digest(response), "Response hash mismatch")
            _require(isinstance(response, dict) and set(response) == set(AgentResponse.__dataclass_fields__), "Invalid response fields")
            _require(isinstance(response["content"], str) and response["model"] == spec["model"], "Invalid response")
            _require(response["provider"] in (None, spec["provider"]), "Response provider mismatch")
            for key in ("input_tokens", "output_tokens"):
                _require(response[key] is None or type(response[key]) is int and response[key] >= 0, "Invalid token count")
            _require(isinstance(call["completed_at"], str), "Missing completion timestamp")
        expected = self.render_turn(call["role"], self._history_before(index),
                                    self._patient_before(index) if call["role"] == "therapist" else None)
        _require(request == expected, "Recorded history is inconsistent with previous responses")
        validate_no_credentials(call)

    def _history_before(self, index: int) -> list[tuple[str, str]]:
        history = [tuple(pair) for pair in self.manifest["baseline_history"]]
        for i in range(0, index - index % 2, 2):
            history.append(tuple(clean_utterance(self.calls[j]["response"]["content"].strip())
                                 for j in (i, i + 1)))
        return history

    def _patient_before(self, index: int) -> str:
        return clean_utterance(self.calls[index - 1]["response"]["content"].strip())

    def render_turn(self, role: str, history: list[tuple[str, str]],
                    patient_turn: str | None = None) -> dict:
        """Build future inputs from saved prompts, settings, and chronological speech."""
        spec = self.manifest["agents"][role]
        parameters = self.manifest["parameters"]
        messages = recorded_messages(self.manifest["opening"], history, role,
                                     self.manifest["history_window"], patient_turn)
        request = render_request(spec["model"], spec["provider"], spec["system_prompt"], messages,
                                 parameters["max_tokens"], parameters["temperature"])
        if parameters["seed"] is not None:
            request["seed"] = parameters["seed"]
        return request

    def reconcile(self, session: Session) -> None:
        """Check transcript consistency and recover pairs saved before a crash.

        A journal response is authoritative only when its pair is complete.
        Existing transcript rows must match; a missing suffix is reconstructed
        without generating those turns again. A pending patient stays in the
        journal and is consumed by the next run.
        """
        _require(session.session_id == self.manifest["session_id"]
                 and session.initial_patient_prompt == self.manifest["opening"],
                 "Session metadata differs from recorded identity or opening")
        for role in ROLES:
            _require(getattr(session, f"{role}_model") == self.manifest["agents"][role]["model"],
                     "Session model differs from recorded model")
        # The last complete pair may contain a pending therapist request.
        completed = [call for call in self.calls if call["response"] is not None]
        pairs = len(completed) // 2
        expected_count = self.manifest["start_turn"] - 1 + pairs
        _require(session.turn_count <= expected_count, "Transcript has turns without completed calls")
        _require(session.get_history()[:self.manifest["start_turn"] - 1] ==
                 [tuple(pair) for pair in self.manifest["baseline_history"]], "Baseline transcript changed")
        for i in range(pairs):
            patient, therapist = completed[2 * i:2 * i + 2]
            number = self.manifest["start_turn"] + i
            p_raw, t_raw = (call["response"]["content"].strip() for call in (patient, therapist))
            p_text, t_text = clean_utterance(p_raw), clean_utterance(t_raw)
            if number <= session.turn_count:
                row = session.transcript[number - 1]
                _require((row.patient_text, row.therapist_text) == (p_text, t_text)
                         and (row.patient_text_raw or row.patient_text) == p_raw
                         and (row.therapist_text_raw or row.therapist_text) == t_raw,
                         "Transcript differs from recorded responses")
            else:
                # Reuse the existing symptom detector; it never changes prompts.
                from dyadic_sim.generation.priors.patient_prior import PatientPrior
                started = PatientPrior(session.case_name).check_symptom_discussion(p_text, number)
                session.append_turn(t_text, p_text, therapist["response"]["output_tokens"],
                                    patient["response"]["output_tokens"], started,
                                    t_raw if t_raw != t_text else None,
                                    p_raw if p_raw != p_text else None)

    def request(self, call: dict) -> dict:
        """Expand the prompt reference into the exact original provider payload."""
        request = json.loads(json.dumps(call["request"]))
        spec = self.manifest["agents"][call["role"]]
        _require(request.pop("system_prompt_ref") == spec["prompt_sha256"], "Unknown prompt reference")
        if spec["provider"] == "anthropic":
            request["system"] = spec["system_prompt"]
        else:
            request["messages"].insert(0, {"role": "system", "content": spec["system_prompt"]})
        return request

    def configure(self, max_tokens: int, temperature: float, seed: int | None) -> dict:
        """Pin generation settings at first use; resume always uses saved values."""
        if self.manifest["parameters"] is None:
            parameters = {"max_tokens": max_tokens, "temperature": temperature, "seed": seed}
            # Validate every provider before persisting or making any model call.
            for spec in self.manifest["agents"].values():
                request = render_request(spec["model"], spec["provider"], spec["system_prompt"],
                                         [Message("user", self.manifest["opening"])], max_tokens, temperature)
                if seed is not None:
                    request["seed"] = seed
                validate_request(request, spec["provider"])
            self.manifest["parameters"] = parameters
            atomic_json(self.directory / "manifest.json", self.manifest)
        return self.manifest["parameters"]

    def complete(self, agent: BaseAgent, turn: int, request: dict) -> AgentResponse:
        """Reuse completed calls; send pending calls using their saved payload."""
        index = (turn - self.manifest["start_turn"]) * 2 + ROLES.index(agent.role)
        spec = self.manifest["agents"][agent.role]
        _require(agent.provider == spec["provider"] and agent.model == spec["model"], "Agent configuration changed")
        validate_request(request, agent.provider)
        if index < len(self.calls):
            call = self.calls[index]
            _require(self.request(call) == request, "Saved inputs differ from resumed history")
            if call["response"] is not None:
                return AgentResponse(**call["response"])
            request = self.request(call)
        else:
            _require(index == len(self.calls), "Attempt to skip a call")
            stored = json.loads(json.dumps(request))
            if agent.provider == "anthropic":
                stored.pop("system")
            else:
                stored["messages"].pop(0)
            stored["system_prompt_ref"] = spec["prompt_sha256"]
            call = {"schema_version": SCHEMA_VERSION, "order": index + 1, "turn": turn,
                    "role": agent.role, "request": stored, "request_sha256": digest(request),
                    "response": None, "response_sha256": None, "created_at": _timestamp(), "completed_at": None}
            self._validate_call(call, index)
            atomic_json(self.directory / f"call_{index + 1:06d}.json", call)
            self.calls.append(call)
            self._save_call_count()
        response = agent.complete_request(request)
        updated = {**call, "response": asdict(response), "response_sha256": digest(asdict(response)),
                   "completed_at": _timestamp()}
        # Validate against the prefix, since the last item is this pending call.
        prefix = self.calls
        self.calls = prefix[:index]
        try:
            self._validate_call(updated, index)
        finally:
            self.calls = prefix
        atomic_json(self.directory / f"call_{index + 1:06d}.json", updated)
        self.calls[index] = updated
        self._save_call_count()
        return response

    def _save_call_count(self) -> None:
        # A durable high-water mark detects deletion of a trailing pending or
        # completed call. Loading allows one extra file if a crash happened
        # between committing a new call file and updating this manifest.
        if self.manifest["call_count"] != len(self.calls):
            updated = {**self.manifest, "call_count": len(self.calls)}
            atomic_json(self.directory / "manifest.json", updated)
            self.manifest = updated

    def replay(self) -> list[dict]:
        """Reconstruct chronological speech offline, including a partial last turn."""
        spoken = [{"role": "therapist", "turn": 0, "content": self.manifest["opening"]}]
        for turn, pair in enumerate(self.manifest["baseline_history"], 1):
            spoken.extend({"role": role, "turn": turn, "content": content}
                          for role, content in zip(ROLES, pair, strict=True))
        spoken.extend({"role": call["role"], "turn": call["turn"],
                       "content": clean_utterance(call["response"]["content"].strip())}
                      for call in self.calls if call["response"] is not None)
        return spoken

    def verify(self, factory: Callable[[str, str, str], BaseAgent]) -> list[dict]:
        """Re-run each saved input independently, comparing exact response text.

        New responses never become history for later verification calls and
        never overwrite the original journal. Differences are expected with
        nondeterministic providers, even when a seed is supplied.
        """
        comparisons = []
        agents = {}
        for call in self.calls:
            if call["response"] is None:
                continue
            role = call["role"]
            spec = self.manifest["agents"][role]
            if role not in agents:
                agents[role] = factory(spec["model"], role, spec["provider"])
            agent = agents[role]
            _require(agent.model == spec["model"] and agent.provider == spec["provider"], "Verification provider or model changed")
            response = agent.complete_request(self.request(call))
            comparisons.append({"order": call["order"], "turn": call["turn"], "role": role,
                                "matches": response.content == call["response"]["content"]})
        return comparisons
