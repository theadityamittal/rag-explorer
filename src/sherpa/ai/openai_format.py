"""Services that speak the OpenAI chat completions format: OpenAI, Gemini and more."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from sherpa.ai.model import (
    Reply,
    ToolCall,
    UnreadableCallError,
    as_json,
    for_model,
    without_thinking,
)


class OpenAIFormat:
    def __init__(
        self,
        *,
        name: str,
        model: str,
        base_url: str | None,
        api_key: str,
        timeout: float,
        think: str = "",
        retries: int = 2,
    ) -> None:
        self.name = name
        self._model = model
        # The client insists on a key, and a server of your own may not have one
        self._client = OpenAI(
            api_key=api_key or "none",
            base_url=base_url,
            timeout=timeout,
            max_retries=retries,
        )
        self._options: dict[str, Any] = {"reasoning_effort": think} if think else {}

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        options = dict(self._options)
        if tools:
            options["tools"] = tools
        response = self._client.chat.completions.create(
            model=self._model,
            messages=for_model(messages, self.name),  # type: ignore[arg-type]
            **options,
        )
        return read_response(response, self.name)


def read_response(response: Any, name: str) -> Reply:
    usage = response.usage
    tokens: dict[str, Any] = {
        "tokens_in": usage.prompt_tokens if usage else 0,
        "tokens_out": usage.completion_tokens if usage else 0,
    }
    if not response.choices:
        return Reply(by=name, **tokens)
    if "malformed" in str(response.choices[0].finish_reason).lower():
        raise UnreadableCallError("the model wrote a tool call that can't be read")
    message = response.choices[0].message
    raw = message.model_dump(exclude_none=True)
    raw.pop("function_call", None)
    return Reply(
        text=without_thinking(message.content or ""),
        tool_calls=tuple(
            ToolCall(c.id, c.function.name, as_json(c.function.arguments))
            for c in message.tool_calls or []
            if c.type == "function"
        ),
        by=name,
        raw=raw,
        **tokens,
    )
