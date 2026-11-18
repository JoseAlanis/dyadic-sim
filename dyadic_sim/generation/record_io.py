"""Durable JSON writes shared by session files and the call journal."""

import json
import os
import re
import tempfile
from pathlib import Path


class RecordError(ValueError):
    """A journal is missing, malformed, inconsistent, or unsafe to persist."""


def validate_no_credentials(value: object) -> None:
    """Reject credential fields and recognizable credentials without logging them.

    Only explicitly allowed request/response fields are serialized. This extra
    guard catches accidental credentials embedded in prompt text as well.
    """
    text = json.dumps(value, ensure_ascii=False)
    if re.search(r'"(?:api_key|authorization|access_token|auth_token|headers)"\s*:', text, re.IGNORECASE):
        raise RecordError("Credential fields cannot be recorded")
    if re.search(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}|\bsk-[A-Za-z0-9_-]{16,}", text):
        raise RecordError("Credential-like content cannot be recorded")
    for name, secret in os.environ.items():
        if (re.search(r"(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET)$", name)
                and len(secret) >= 8 and secret in text):
            raise RecordError("Configured credentials cannot be recorded")


def atomic_text(path: Path, text: str) -> None:
    """Replace a file only after its new contents have reached disk.

    A temporary file in the same directory makes replacement atomic. Readers
    see either the old checkpoint or the new one, never a partial JSON object.
    """
    validate_no_credentials(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        # POSIX supports flushing directory entries after replacement. Windows
        # still gets atomic replacement and a flushed file without this step.
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: dict) -> None:
    """Write inspectable UTF-8 JSON without exposing client configuration."""
    validate_no_credentials(value)
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
