"""
dyadic_sim/generation/agents/base_agent.py

Abstract base class for all LLM agent wrappers.
Every provider (Claude, OpenAI, Ollama) implements this interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Message:
    """A single message in a conversation."""
    role: str          # "system", "user", or "assistant"
    content: str


@dataclass
class AgentResponse:
    """The response from an agent turn."""
    content: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    provider: str | None = None


class BaseAgent(ABC):
    """
    Abstract agent. Every provider subclass must implement `complete`.

    The agent is stateless: it receives the full conversation context
    on each call and returns a response. State is managed externally
    by the simulation layer and injected into the context each turn.
    """

    provider = "custom"

    def __init__(self, model: str, role: str):
        """
        Args:
            model:  The model identifier (e.g. "llama3.1", "gpt-4o")
            role:   The dyadic role this agent plays ("therapist" or "patient")
        """
        self.model = model
        self.role = role

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        messages: list[Message],
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> AgentResponse:
        """
        Send a completion request to the underlying model.

        Args:
            system_prompt:  The role + prior context, built by TurnManager
            messages:       Conversation history (user/assistant alternating)
            max_tokens:     Maximum tokens to generate
            temperature:    Sampling temperature

        Returns:
            AgentResponse with content and usage metadata
        """

    def render_request(
        self, system_prompt: str, messages: list[Message],
        max_tokens: int = 512, temperature: float = 0.7,
    ) -> dict:
        """Render only model inputs, never transport settings or credentials.

        Provider wrappers send this exact payload. Keeping rendering separate
        from sending lets the journal commit the request before the API call.
        """
        return render_request(self.model, self.provider, system_prompt, messages,
                              max_tokens, temperature)

    def complete_request(self, request: dict) -> AgentResponse:
        """Compatibility adapter for custom agents implementing only complete()."""
        if "seed" in request:
            raise ValueError("Custom agents must implement complete_request to support seeds")
        messages = request["messages"]
        return self.complete(
            system_prompt=messages[0]["content"],
            messages=[Message(**m) for m in messages[1:]],
            max_tokens=request["max_tokens"], temperature=request["temperature"],
        )

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the model / provider is reachable."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model}, role={self.role})"


def render_request(
    model: str, provider: str, system_prompt: str, messages: list[Message],
    max_tokens: int, temperature: float,
) -> dict:
    """Pure provider rendering shared by live agents and journal validation."""
    formatted = [
        {"role": msg.role, "content": msg.content} for msg in messages
        if provider in {"ollama", "custom"} or msg.role in {"user", "assistant"}
    ]
    request = {"model": model, "messages": formatted,
               "max_tokens": max_tokens, "temperature": temperature}
    if provider == "anthropic":
        request["system"] = system_prompt
    else:
        request["messages"] = [{"role": "system", "content": system_prompt}, *formatted]
    return request
