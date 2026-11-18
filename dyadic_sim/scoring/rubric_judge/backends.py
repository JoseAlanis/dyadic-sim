"""Model backends for rubric-judge completions."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Provider = Literal["ollama", "openai", "anthropic"]
PROVIDERS: tuple[str, ...] = ("ollama", "openai", "anthropic")


@dataclass
class CompletionResult:
    content: str
    model: str
    response_id: str | None = None
    usage: dict[str, Any] | None = None
    latency_seconds: float | None = None


class JudgeBackend(Protocol):
    """Anything that can answer a system + user prompt with text."""

    model: str

    def complete(self, system: str, user: str) -> CompletionResult: ...

    def describe(self) -> dict[str, Any]: ...


@dataclass
class BackendConfig:
    """Model connection and sampling settings."""

    model: str = "qwen2.5:14b"
    provider: Provider = "ollama"
    base_url: str | None = None
    temperature: float = 0.0
    seed: int | None = 1234
    max_tokens: int = 600
    timeout: float | None = None
    json_mode: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {self.provider!r}; expected one of {PROVIDERS}")


class OpenAICompatibleBackend:
    """Ollama (local) or any OpenAI-compatible chat-completions endpoint."""

    def __init__(self, config: BackendConfig):
        from openai import OpenAI

        self.config = config
        self.model = config.model
        if config.provider == "ollama":
            root = (config.base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
            self._ollama_root: str | None = root.removesuffix("/v1")
            self._client = OpenAI(
                base_url=f"{self._ollama_root}/v1",
                api_key="ollama",  # ignored by Ollama, required by the client
                timeout=config.timeout or float(os.getenv("OLLAMA_TIMEOUT", "300")),
                max_retries=int(os.getenv("OLLAMA_MAX_RETRIES", "2")),
            )
        else:
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is required for provider 'openai'")
            self._ollama_root = None
            self._client = OpenAI(
                api_key=key, base_url=config.base_url, timeout=config.timeout or 180, max_retries=2
            )

    def complete(self, system: str, user: str) -> CompletionResult:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            **self.config.extra,
        }
        if self.config.seed is not None:
            request["seed"] = self.config.seed
        if self.config.json_mode:
            request["response_format"] = {"type": "json_object"}
        started = time.monotonic()
        response = self._client.chat.completions.create(**request)
        return CompletionResult(
            content=response.choices[0].message.content or "",
            model=response.model,
            response_id=response.id,
            usage=response.usage.model_dump() if response.usage else None,
            latency_seconds=round(time.monotonic() - started, 3),
        )

    def describe(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "provider": self.config.provider,
            "model": self.model,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "max_tokens": self.config.max_tokens,
            "json_mode": self.config.json_mode,
        }
        if self._ollama_root:
            info.update(ollama_model_metadata(self._ollama_root, self.model))
        return info


class AnthropicBackend:
    """Claude models through the Anthropic Messages API (opt-in, paid)."""

    def __init__(self, config: BackendConfig):
        import anthropic

        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is required for provider 'anthropic'")
        self.config = config
        self.model = config.model
        self._client = anthropic.Anthropic(timeout=config.timeout or 180, max_retries=2)

    def complete(self, system: str, user: str) -> CompletionResult:
        started = time.monotonic()
        response = self._client.messages.create(
            model=self.model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            **self.config.extra,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return CompletionResult(
            content=text,
            model=response.model,
            response_id=response.id,
            usage=response.usage.model_dump() if response.usage else None,
            latency_seconds=round(time.monotonic() - started, 3),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "provider": "anthropic",
            "model": self.model,
            "temperature": self.config.temperature,
            "seed": None,
            "max_tokens": self.config.max_tokens,
            "json_mode": False,
        }


def ollama_model_metadata(root: str, model: str) -> dict[str, Any]:
    """Read model provenance from Ollama when available."""
    try:
        with urllib.request.urlopen(f"{root}/api/tags", timeout=5) as response:
            models = json.load(response).get("models", [])
    except (OSError, ValueError):
        return {}
    wanted = {model, f"{model}:latest"}
    for entry in models:
        if entry.get("name") in wanted or entry.get("model") in wanted:
            details = entry.get("details") or {}
            return {
                "model_digest": entry.get("digest"),
                "model_family": details.get("family"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
            }
    return {"model_digest": None, "model_available_locally": False}


def build_backend(config: BackendConfig) -> JudgeBackend:
    if config.provider == "anthropic":
        return AnthropicBackend(config)
    return OpenAICompatibleBackend(config)
