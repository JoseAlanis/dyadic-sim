"""Synthetic end-to-end checks of durable calls, replay, and interrupted sessions."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import dyadic_sim.generation.dyad as dyad_mod
import dyadic_sim.generation.session as session_mod
from dyadic_sim.generation.agents.base_agent import AgentResponse, BaseAgent, Message
from dyadic_sim.generation.agents.claude_agent import ClaudeAgent
from dyadic_sim.generation.agents.local_agent import LocalAgent
from dyadic_sim.generation.agents.openai_agent import OpenAIAgent
from dyadic_sim.generation.dyad import Dyad
from dyadic_sim.generation.priors.patient_prior import PatientPrior
from dyadic_sim.generation.records import RecordError, SessionRecords, digest


class FakeAgent(BaseAgent):
    """Deterministic response with raw formatting and a replaceable failure point."""

    def __init__(self, model, role):
        super().__init__(model, role)
        self.requests = []
        self.fail = False
        self.changed = False
        # SDK internals must never be inspected by the recorder.
        self.api_key = "invented-client-credential"
        self.headers = {"Authorization": "invented-header-credential"}

    def complete(self, system_prompt, messages, max_tokens=512, temperature=0.7):
        request = self.render_request(system_prompt, messages, max_tokens, temperature)
        return self.complete_request(request)

    def complete_request(self, request):
        self.requests.append(json.loads(json.dumps(request)))
        if self.fail:
            raise RuntimeError("synthetic interruption")
        suffix = " changed" if self.changed else ""
        return AgentResponse(f'  {self.role}: speech {len(request["messages"])}{suffix}  ',
                             self.model, 11, 7, self.provider)

    def is_available(self):
        return True


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions")
    built = []

    def factory(model, role):
        agent = FakeAgent(model, role)
        built.append(agent)
        return agent

    monkeypatch.setattr(dyad_mod, "build_agent", factory)
    return tmp_path, built


def dyad(**kwargs):
    return Dyad("synthetic-model", "synthetic-model", "no_complaint", orientation="cbt", **kwargs)


def snapshot(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def test_completed_records_contain_exact_requests_responses_and_metadata(setup):
    d = dyad()
    session = d.run(2, max_tokens=37, temperature=0.2)
    journal = SessionRecords.load(session.session_dir)
    assert journal.manifest["schema_version"] == 1
    assert journal.manifest["parameters"] == {"max_tokens": 37, "temperature": 0.2, "seed": None}
    assert journal.manifest["session_metadata"]["case_name"] == "no_complaint"
    assert [(c["order"], c["turn"], c["role"]) for c in journal.calls] == [
        (1, 1, "patient"), (2, 1, "therapist"), (3, 2, "patient"), (4, 2, "therapist")]
    for i, call in enumerate(journal.calls):
        agent = d.patient_agent if call["role"] == "patient" else d.therapist_agent
        assert journal.request(call) == agent.requests[i // 2]
        assert call["response"]["content"].startswith("  ")  # Unstripped provider output.
        assert call["response"]["input_tokens"] == 11
        assert call["response_sha256"] == digest(call["response"])
    request = journal.request(journal.calls[2])
    assert [m["role"] for m in request["messages"]] == ["system", "user", "assistant", "user"]
    assert [m["content"] for m in request["messages"]][2:] == [
        session.transcript[0].patient_text, session.transcript[0].therapist_text]
    # Rendered system prompts are stored once, referenced by each ordered call.
    assert "system_prompt_ref" in journal.calls[0]["request"]
    assert journal.calls[0]["request"]["messages"][0]["role"] == "user"
    meta = json.loads((session.session_dir / "metadata.json").read_text())
    assert meta["pdf_transcript_path"] == session._pdf_path.name
    assert meta["turn_count"] == 2


def test_offline_replay_and_cli_inspection_are_read_only(setup, monkeypatch):
    session = dyad().run(2)
    before = snapshot(session.session_dir)
    monkeypatch.setattr(dyad_mod, "build_agent", lambda *a: pytest.fail("LLM constructed during replay"))
    journal = SessionRecords.load(session.session_dir)
    spoken = journal.replay()
    assert spoken == [{"role": "therapist", "turn": 0, "content": session.initial_patient_prompt},
                      *[{"role": role, "turn": row.turn, "content": getattr(row, f"{role}_text")}
                        for row in session.transcript for role in ("patient", "therapist")]]
    # Integration through the installed command dispatch; no network or model needed.
    result = subprocess.run([sys.executable, "-c",
                             "from dyadic_sim.cli import main; main()", "session-records",
                             str(session.session_dir), "--mode", "replay"],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == spoken
    assert snapshot(session.session_dir) == before


def test_verification_reuses_original_inputs_and_does_not_replace_responses(setup):
    session = dyad().run(2)
    journal = SessionRecords.load(session.session_dir)
    before = snapshot(session.session_dir)
    built = []

    def factory(model, role, provider):
        agent = FakeAgent(model, role)
        agent.changed = role == "patient"
        built.append(agent)
        return agent

    result = journal.verify(factory)
    assert [r["matches"] for r in result] == [False, True, False, True]
    for agent in built:
        assert agent.requests == [journal.request(c) for c in journal.calls if c["role"] == agent.role]
    assert snapshot(session.session_dir) == before
    assert all(r["matches"] for r in journal.verify(lambda m, r, p: FakeAgent(m, r)))


def test_resume_between_patient_and_therapist_preserves_history_and_settings(setup, monkeypatch):
    d = dyad(patient_prior=PatientPrior("invented", profile_text="I restore old clocks."))
    d.therapist_agent.fail = True
    with pytest.raises(RuntimeError, match="interruption"):
        d.run(3, max_tokens=41, temperature=0.1)
    saved = SessionRecords.load(d.session.session_dir)
    assert len(saved.calls) == 2
    assert saved.calls[0]["response"] is not None
    assert saved.calls[1]["response"] is None
    assert d.session.turn_count == 0
    old_patient_request = saved.request(saved.calls[0])
    old_therapist_request = saved.request(saved.calls[1])
    # No YAML file or supplied prior is required for continuation.
    monkeypatch.setattr(dyad_mod, "build_patient_prior", lambda *a: pytest.fail("patient prior rebuilt"))
    monkeypatch.setattr(dyad_mod, "build_therapist_prior", lambda *a: pytest.fail("therapist prior rebuilt"))
    resumed = dyad(session_id=d.session.session_id)
    session = resumed.run(3, max_tokens=99, temperature=0.9)
    assert len(resumed.patient_agent.requests) == 2  # P1 reused, P2 and P3 generated.
    assert len(resumed.therapist_agent.requests) == 3
    assert resumed.therapist_agent.requests[0] == old_therapist_request
    journal = SessionRecords.load(session.session_dir)
    assert journal.request(journal.calls[0]) == old_patient_request
    assert [c["order"] for c in journal.calls] == list(range(1, 7))
    assert [r.turn for r in session.transcript] == [1, 2, 3]
    assert journal.manifest["parameters"]["max_tokens"] == 41
    request = resumed.patient_agent.requests[0]
    assert [m["content"] for m in request["messages"]][2:] == [
        session.transcript[0].patient_text, session.transcript[0].therapist_text]


def test_pending_patient_request_is_durable_and_retried_exactly(setup):
    d = dyad()
    d.patient_agent.fail = True
    with pytest.raises(RuntimeError):
        d.run(1)
    journal = SessionRecords.load(d.session.session_dir)
    assert len(journal.calls) == 1 and journal.calls[0]["response"] is None
    request = journal.request(journal.calls[0])
    resumed = dyad(session_id=d.session.session_id)
    resumed.run(1)
    assert resumed.patient_agent.requests == [request]


def test_resume_recovers_pair_before_transcript_commit_without_llm_calls(setup, monkeypatch):
    d = dyad()
    monkeypatch.setattr(d.session, "append_turn", Mock(side_effect=OSError("synthetic write interruption")))
    with pytest.raises(OSError):
        d.run(1)
    assert all(c["response"] is not None for c in SessionRecords.load(d.session.session_dir).calls)
    resumed = dyad(session_id=d.session.session_id)
    assert resumed.session.turn_count == 1
    resumed.run(0)
    assert not resumed.patient_agent.requests and not resumed.therapist_agent.requests
    assert session_mod.resume_session(d.session.session_id).turn_count == 1
    assert len(SessionRecords.load(d.session.session_dir).calls) == 2


def test_uninterrupted_and_resumed_runs_match(setup):
    straight = dyad().run(3)
    partial = dyad().run(1)
    resumed = dyad(session_id=partial.session_id).run(2)
    assert resumed.get_history() == straight.get_history()
    a, b = (SessionRecords.load(s.session_dir) for s in (straight, resumed))
    assert [a.request(c) for c in a.calls] == [b.request(c) for c in b.calls]


@pytest.mark.parametrize("damage", ["missing_manifest", "bad_manifest", "unknown_schema", "missing_call",
                                    "bad_call", "changed_prompt", "changed_request", "changed_response",
                                    "bad_transcript", "changed_opening", "missing_metadata", "bad_order"])
def test_missing_or_corrupted_records_fail_before_model_creation(setup, monkeypatch, damage):
    session = dyad().run(2)
    directory = session.session_dir
    manifest_path = directory / "records" / "manifest.json"
    call_path = directory / "records" / "call_000002.json"
    if damage == "missing_manifest":
        manifest_path.unlink()
    elif damage == "bad_manifest":
        manifest_path.write_text("{")
    elif damage in {"unknown_schema", "changed_prompt"}:
        manifest = json.loads(manifest_path.read_text())
        if damage == "unknown_schema":
            manifest["schema_version"] = 99
        else:
            manifest["agents"]["patient"]["system_prompt"] += " changed"
        manifest_path.write_text(json.dumps(manifest))
    elif damage == "missing_call":
        call_path.unlink()
    elif damage == "bad_call":
        call_path.write_text("{")
    elif damage in {"changed_request", "changed_response", "bad_order"}:
        call = json.loads(call_path.read_text())
        if damage == "changed_request":
            call["request"]["messages"].reverse()
        elif damage == "changed_response":
            call["response"]["content"] += " changed"
        else:
            call["order"] = 88
        call_path.write_text(json.dumps(call))
    elif damage == "bad_transcript":
        (directory / "transcript.jsonl").write_text("{\n")
    elif damage == "changed_opening":
        path = directory / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["initial_patient_prompt"] = "Changed opening"
        path.write_text(json.dumps(metadata))
    elif damage == "missing_metadata":
        (directory / "metadata.json").unlink()
    before = snapshot(directory)
    monkeypatch.setattr(dyad_mod, "build_agent", lambda *a: pytest.fail("model constructed"))
    with pytest.raises(RecordError):
        SessionRecords.load(directory)
    with pytest.raises((RecordError, ValueError, OSError)):
        dyad(session_id=session.session_id)
    assert snapshot(directory) == before


def test_journal_validates_history_even_if_request_hash_is_updated(setup):
    session = dyad().run(2)
    journal = SessionRecords.load(session.session_dir)
    call = journal.calls[2]
    call["request"]["messages"][-1]["content"] = "Invented extra utterance"
    call["request_sha256"] = digest(journal.request(call))
    (journal.directory / "call_000003.json").write_text(json.dumps(call))
    with pytest.raises(RecordError, match="history"):
        SessionRecords.load(session.session_dir)


def test_client_credentials_and_environment_are_not_serialized(setup, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "invented-environment-credential")
    session = dyad().run(1)
    files = snapshot(session.session_dir)
    serialized = b" ".join(value for name, value in files.items() if not name.endswith(".pdf"))
    for value in (b"invented-client-credential", b"invented-header-credential", b"invented-environment-credential"):
        assert value not in serialized
    assert session.transcript[0].patient_text not in capsys.readouterr().out


def test_credentials_in_prompt_content_are_rejected_without_writing(setup, monkeypatch):
    secret = "invented-private-api-credential"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    with pytest.raises(RecordError, match="credentials"):
        dyad(patient_prior=PatientPrior("synthetic", profile_text=secret))
    assert not list(setup[0].rglob("manifest.json"))


def test_unsupported_seed_fails_before_any_call(setup):
    d = dyad()
    # Anthropic's existing API has no seed parameter.
    for spec in d.records.manifest["agents"].values():
        spec["provider"] = "anthropic"
    with pytest.raises(RecordError, match="fields"):
        d.run(1, seed=23)
    assert not d.patient_agent.requests and not d.therapist_agent.requests


@pytest.mark.parametrize("agent_class", [OpenAIAgent, LocalAgent, ClaudeAgent])
def test_provider_payload_recorded_is_exactly_what_sdk_receives(agent_class):
    # Bypass SDK construction so neither credentials nor network are needed.
    agent = object.__new__(agent_class)
    BaseAgent.__init__(agent, "synthetic-model", "patient")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="invented reply"))],
        content=[SimpleNamespace(text="invented reply")],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=5, input_tokens=3, output_tokens=5),
    )
    agent._client = Mock()
    agent._client.messages.create.return_value = response
    agent._client.chat.completions.create.return_value = response
    messages = [Message("user", "  exact input\n"), Message("assistant", "prior reply")]
    expected = agent.render_request(" system\n", messages, 31, 0.3)
    result = agent.complete(" system\n", messages, 31, 0.3)
    endpoint = agent._client.messages.create if agent.provider == "anthropic" else agent._client.chat.completions.create
    endpoint.assert_called_once_with(**expected)
    assert asdict(result)["provider"] == agent.provider


def test_configurable_output_directory_and_saved_history_window(setup, monkeypatch):
    from dyadic_sim.generation import turn_manager
    monkeypatch.setattr(turn_manager, "HISTORY_WINDOW", 1)
    directory = setup[0] / "portable-output"
    first = dyad(sessions_dir=directory).run(2)
    monkeypatch.setattr(turn_manager, "HISTORY_WINDOW", None)
    resumed = dyad(session_id=first.session_id, sessions_dir=directory)
    resumed.run(1)
    journal = SessionRecords.load(first.session_dir)
    assert journal.manifest["history_window"] == 1
    assert len(resumed.patient_agent.requests[0]["messages"]) == 3  # system plus P2/T2


def test_interrupted_atomic_replace_preserves_previous_record(setup, monkeypatch):
    from dyadic_sim.generation import record_io
    path = setup[0] / "checkpoint.json"
    record_io.atomic_json(path, {"state": "old"})
    monkeypatch.setattr(record_io.os, "replace", Mock(side_effect=OSError("synthetic replace failure")))
    with pytest.raises(OSError):
        record_io.atomic_json(path, {"state": "new"})
    assert json.loads(path.read_text()) == {"state": "old"}
    assert [p.name for p in path.parent.iterdir()] == ["checkpoint.json"]


def test_missing_last_patient_record_is_detected_after_interruption(setup):
    d = dyad()
    d.therapist_agent.fail = True
    with pytest.raises(RuntimeError):
        d.run(1)
    # Both a completed patient call and pending therapist call are durable,
    # even though there is no transcript row or metadata turn count yet.
    for path in (d.session.session_dir / "records").glob("call_*.json"):
        path.unlink()
    with pytest.raises(RecordError, match="call count"):
        SessionRecords.load(d.session.session_dir)


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_seed_is_recorded_sent_and_reused_on_resume(setup, monkeypatch, provider):
    monkeypatch.setattr(FakeAgent, "provider", provider)
    monkeypatch.setattr(dyad_mod, "build_recorded_agent", lambda model, role, p: FakeAgent(model, role))
    d = dyad()
    first = d.run(1, seed=19)
    resumed = dyad(session_id=first.session_id)
    resumed.run(1)
    journal = SessionRecords.load(first.session_dir)
    assert journal.manifest["parameters"]["seed"] == 19
    assert all(journal.request(call)["seed"] == 19 for call in journal.calls)
    assert all(request["seed"] == 19 for agent in (resumed.patient_agent, resumed.therapist_agent)
               for request in agent.requests)


def test_credentials_in_metadata_are_rejected_before_persisting(setup, monkeypatch):
    secret = "invented-metadata-secret-value"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    with pytest.raises(RecordError, match="credentials"):
        dyad(patient_prior=PatientPrior("synthetic", symptoms=secret))
    assert not list(setup[0].rglob("metadata.json"))


@pytest.mark.parametrize("payload", ['{"schema_version": 1, "schema_version": 2}',
                                     '{"schema_version": NaN}'])
def test_nonstandard_or_ambiguous_json_is_rejected(setup, payload):
    session = dyad().run(0)
    (session.session_dir / "records" / "manifest.json").write_text(payload)
    with pytest.raises(RecordError):
        SessionRecords.load(session.session_dir)
