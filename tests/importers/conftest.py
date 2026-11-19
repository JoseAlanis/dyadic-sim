"""Entirely fictional fixtures following the verified official release schemas."""

from __future__ import annotations

import csv
import json

import pytest


@pytest.fixture
def source_records():
    return {
        "cactus": [{"thought": "My paper kite needs a new tail.", "patterns": ["mental filtering"],
                    "intake_form": "Fictional adult who enjoys making kites.", "cbt_technique": "reframing",
                    "cbt_plan": "Discuss the fictional kite.", "attitude": "neutral",
                    "dialogue": "Counselor: What happened with your kite?\nClient: It fell.\nI can try again.\nCounselor: Where would you begin?\nClient: With the tail."}],
        "magnet": [{"AI_client": {"intake_form": "Fictional kite maker.", "attitude": "neutral",
                                  "attitude_instruction": "Respond briefly.", "dialogue_history_init": "",
                                  "dialogue_history": None},
                    "AI_counselor": {"CBT": "Reframing", "Response": "Question"},
                    "dialogue": [{"role": "counselor", "message": "What happened with your kite?"},
                                 {"role": "client", "message": "It fell."},
                                 {"role": "client", "message": "I can try again."},
                                 {"role": "counselor", "message": "Where would you begin?"}]}],
        "graph2counsel": [{"patient": 1, "session": 2, "variation": 0,
                           "cpg": {"edges": [["kite fell", "excitatory", "try again"]]},
                           "profile": "A fictional kite maker.", "counselor_strategies": ["ask a question"],
                           "dialog": [{"speaker": "counselor", "message": "What happened with your kite?"},
                                      {"speaker": "client", "message": "It fell."}]}],
        "annomi": [
            {"transcript_id": "2", "mi_quality": "high", "video_title": "Fictional demonstration",
             "video_url": "https://example.org/fictional", "topic": "kite making", "utterance_id": "10",
             "interlocutor": "client", "timestamp": "00:00:10", "utterance_text": "I can try again.",
             "main_therapist_behaviour": "n/a", "client_talk_type": "change"},
            {"transcript_id": "2", "mi_quality": "high", "video_title": "Fictional demonstration",
             "video_url": "https://example.org/fictional", "topic": "kite making", "utterance_id": "2",
             "interlocutor": "therapist", "timestamp": "00:00:02", "utterance_text": "Where would you begin?",
             "main_therapist_behaviour": "question", "client_talk_type": "n/a"},
        ],
    }


@pytest.fixture
def write_source(tmp_path):
    def write(dataset, records, name=None):
        path = tmp_path / (name or (dataset + (".csv" if dataset == "annomi" else ".json")))
        if dataset == "annomi":
            from dyadic_sim.importers.annomi import REQUIRED
            fields = list(records[0]) if records else sorted(REQUIRED)
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        else:
            path.write_text(json.dumps(records), encoding="utf-8")
        return path
    return write
