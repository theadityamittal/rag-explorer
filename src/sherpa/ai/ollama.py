"""Models on your own computer, through Ollama.

This uses Ollama's own API rather than its OpenAI-style one, because only here can a
request say how much text the model must be able to hold. Ollama's default depends on
the computer and can be as low as 4,000 tokens. What doesn't fit is cut off without a
word, and Sherpa's rules are at the top.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from sherpa.ai.model import (
    AIError,
    Reply,
    ToolCall,
    UnreadableCallError,
    as_json,
    for_model,
    without_thinking,
)


class Ollama:
    def __init__(
        self,
        *,
        name: str,
        model: str,
        base_url: str,
        timeout: float,
        context: int,
        think: str = "",
        api_key: str = "",
    ) -> None:
        self.name = name
        self._model = model
        self._url = base_url.rstrip("/").removesuffix("/v1")
        self._context = context
        self._think = {"": None, "none": False, "off": False, "on": True}.get(
            think, think
        )
        self._http = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=5),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": _to_ollama(for_model(messages, self.name)),
            "stream": False,
            "truncate": False,  # refuse what doesn't fit instead of cutting it off
            "options": {"num_ctx": self._context},
        }
        if tools:
            request["tools"] = tools
        if self._think is not None:
            request["think"] = self._think
        answer = self._post("/api/chat", request)

        if answer.get("prompt_eval_count", 0) >= self._context - 1:
            # Versions of Ollama that don't know "truncate" cut the start off
            raise AIError("the prompt didn't fit. Raise AI_CONTEXT, or update Ollama")

        message = answer["message"]
        return Reply(
            text=without_thinking(message.get("content") or ""),
            tool_calls=tuple(
                ToolCall(
                    c.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    c["function"]["name"],
                    as_json(c["function"].get("arguments")),
                )
                for c in message.get("tool_calls") or []
            ),
            tokens_in=answer.get("prompt_eval_count", 0),
            tokens_out=answer.get("eval_count", 0),
            by=self.name,
        )

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.post(f"{self._url}{path}", json=body)
        except httpx.ConnectError as e:
            raise AIError(
                f"Ollama isn't answering at {self._url}. Is it installed and open?"
            ) from e
        except httpx.TimeoutException as e:
            raise AIError("the model took too long to answer") from e
        try:
            answer: dict[str, Any] = response.json()
        except ValueError as e:
            raise AIError(
                f"Ollama answered with error {response.status_code}",
                status_code=response.status_code,
            ) from e
        if response.status_code == 404:
            raise AIError(
                f"Ollama doesn't have {self._model} yet. Run: ollama pull {self._model}",
                status_code=404,
            )
        if response.is_error or "message" not in answer:
            problem = str(answer.get("error", response.status_code))
            # "invalid Inkling2 tool call: ...", "error parsing tool call: ..."
            is_bad_call = "tool call" in problem.lower()
            if is_bad_call:  # the model's own mistake, so without the status
                raise UnreadableCallError(f"Ollama said: {problem}")
            raise AIError(f"Ollama said: {problem}", status_code=response.status_code)
        return answer


def _to_ollama(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Arguments are objects there, and a result names its tool instead of an id."""
    names: dict[str, str] = {}
    ready = []
    for message in messages:
        if calls := message.get("tool_calls"):
            names |= {c["id"]: c["function"]["name"] for c in calls}
            ready.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": c["function"]["name"],
                                "arguments": json.loads(c["function"]["arguments"]),
                            }
                        }
                        for c in calls
                    ],
                }
            )
        elif message["role"] == "tool":
            ready.append(
                {
                    "role": "tool",
                    "tool_name": names.get(message["tool_call_id"], ""),
                    "content": message["content"],
                }
            )
        else:
            ready.append({"role": message["role"], "content": message["content"] or ""})
    return ready
