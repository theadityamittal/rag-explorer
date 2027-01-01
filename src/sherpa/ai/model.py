"""What the rest of Sherpa knows about AI models: one method, whoever provides it.

Messages and tools are in the OpenAI chat completions format, which is the nearest
thing to a common one. A provider turns them into its own format and back.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

_SENT = "_sent"  # the message in its maker's own words, for that maker only


class AIError(Exception):
    """The model can't be used, with words that say what to do about it.

    ``status_code`` is what the service answered, if it did.
    """

    def __init__(self, words: str = "", *, status_code: int = 0) -> None:
        super().__init__(words)
        self.status_code = status_code


class UnreadableCallError(AIError):
    """The model tried to use a tool, but what it wrote can't be read. Worth asking
    again: nothing has run."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON


@dataclass(frozen=True)
class Reply:
    """What the model said, or which tools it wants."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tokens_in: int = 0
    tokens_out: int = 0
    by: str = ""  # which model, like "ollama/qwen3"
    raw: dict[str, Any] = field(default_factory=dict)
    """The message as the provider sent it. Some attach fields to a tool call, like
    Gemini's thought signatures, and refuse the next request without them."""

    def as_message(self) -> dict[str, Any]:
        """For the conversation, so the next request can carry it."""
        message: dict[str, Any] = {
            "role": "assistant",
            "content": self.text or None,
            _SENT: {"by": self.by, "message": self.raw},
        }
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in self.tool_calls
            ]
        return message


class Model(Protocol):
    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply: ...


def for_model(messages: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The conversation as one model can read it.

    Its own replies go back exactly as it sent them. Tool calls that another model
    made, before it failed halfway through a message, are retold in plain words: ids
    and signatures from one service mean nothing to the next.
    """
    ready: list[dict[str, Any]] = []
    retold: dict[str, str] = {}
    for message in messages:
        sent = message.get(_SENT)
        plain = {k: v for k, v in message.items() if k != _SENT}
        calls = message.get("tool_calls") or []
        if sent and sent["by"] == name and sent["message"]:
            ready.append(sent["message"])
        elif sent and calls and sent["by"] != name:
            retold |= {
                c["id"]: f"{c['function']['name']} {c['function']['arguments']}"
                for c in calls
            }
        elif message.get("tool_call_id") in retold:
            note = f"- {retold[message['tool_call_id']]}: {message['content']}"
            if "\n\n(Done so far" not in ready[-1]["content"]:
                note = (
                    "\n\n(Done so far for this message. This isn't from the "
                    f"volunteer.)\n{note}"
                )
            else:
                note = f"\n{note}"
            ready[-1] = {**ready[-1], "content": ready[-1]["content"] + note}
        else:
            ready.append(plain)
    return ready


_THOUGHT = r"(?:think|thinking|thought)"


def without_thinking(text: str) -> str:
    """Take out thinking that a model wrote into its reply.

    Some do it even with thinking off, or leave only the closing tag. What comes after
    the last one is what they meant to say.
    """
    text = re.sub(rf"<{_THOUGHT}>.*?</{_THOUGHT}>", "", text, flags=re.S | re.I)
    before, *after = re.split(rf"</{_THOUGHT}>", text, flags=re.I)
    if after:
        text = next((part for part in reversed(after) if part.strip()), before)
    return re.split(rf"<{_THOUGHT}>", text, maxsplit=1, flags=re.I)[0].strip()


def as_json(arguments: Any) -> str:
    """Tool arguments as JSON text, whichever way the provider sent them."""
    if isinstance(arguments, str):
        return arguments or "{}"
    return json.dumps(arguments or {}, ensure_ascii=False)
