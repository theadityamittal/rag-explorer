"""LLM provider interface and shared types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ModelRole(Enum):
    """Identifies the purpose of an LLM call for routing."""

    REASONING = "reasoning"
    GENERATION = "generation"


@dataclass(frozen=True)
class ToolCall:
    """A tool the model asked for, in the chat completions API's own format."""

    id: str
    name: str
    arguments: str  # JSON object, as the model wrote it
    raw: dict[str, Any] = field(default_factory=dict)

    def to_message(self) -> dict[str, Any]:
        """The entry to send back in the assistant message.

        ``raw`` goes back untouched when there is one: Gemini 3 models attach a
        signature to each call and refuse the next request without it.
        """
        return self.raw or {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class LLMResponse:
    """Immutable response from an LLM invocation."""

    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    tool_calls: tuple[ToolCall, ...] = ()

    def estimated_cost(
        self, *, input_price_per_1m: float, output_price_per_1m: float
    ) -> float:
        """Calculate estimated cost in USD."""
        input_cost = (self.input_tokens / 1_000_000) * input_price_per_1m
        output_cost = (self.output_tokens / 1_000_000) * output_price_per_1m
        return round(input_cost + output_cost, 8)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def invoke(
        self,
        *,
        messages: list[dict[str, Any]],
        model_id: str,
        max_tokens: int = 1000,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send messages to an LLM and return the response.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            model_id: The model identifier to use.
            max_tokens: Maximum output tokens.
            tools: Tools the model may call, in the chat completions format.

        Returns:
            LLMResponse with text, tool calls, token counts, and model_id.
        """
