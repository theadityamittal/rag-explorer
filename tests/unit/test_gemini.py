"""Tests for Gemini LLM provider."""

from unittest.mock import MagicMock, patch

import pytest

from llm.provider import LLMResponse


class TestGeminiProvider:
    def _mock_completion(self, text="Hello", input_tokens=10, output_tokens=5):
        """Create a mock openai chat completion response."""
        choice = MagicMock()
        choice.message.content = text
        response = MagicMock()
        response.choices = [choice]
        response.usage.prompt_tokens = input_tokens
        response.usage.completion_tokens = output_tokens
        return response

    @patch("llm.gemini.OpenAI")
    def test_invoke_returns_llm_response(self, mock_openai_cls):
        from llm.gemini import GeminiProvider

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._mock_completion(
            text="The refund policy is...", input_tokens=50, output_tokens=20
        )

        provider = GeminiProvider(api_key="test-key")
        result = provider.invoke(
            messages=[{"role": "user", "content": "What is the refund policy?"}],
            model_id="gemini-2.5-flash-lite",
        )

        assert isinstance(result, LLMResponse)
        assert result.text == "The refund policy is..."
        assert result.input_tokens == 50
        assert result.output_tokens == 20
        assert result.model_id == "gemini-2.5-flash-lite"

    @patch("llm.gemini.OpenAI")
    def test_invoke_passes_max_tokens(self, mock_openai_cls):
        from llm.gemini import GeminiProvider

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._mock_completion()

        provider = GeminiProvider(api_key="test-key")
        provider.invoke(
            messages=[{"role": "user", "content": "hi"}],
            model_id="gemini-2.5-flash-lite",
            max_tokens=2000,
        )

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["max_tokens"] == 2000

    @patch("llm.gemini.OpenAI")
    def test_invoke_passes_messages_as_is(self, mock_openai_cls):
        from llm.gemini import GeminiProvider

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._mock_completion()

        messages = [
            {"role": "system", "content": "You are an onboarding assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ]

        provider = GeminiProvider(api_key="test-key")
        provider.invoke(messages=messages, model_id="gemini-2.5-flash")

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["messages"] == messages

    @patch("llm.gemini.OpenAI")
    def test_invoke_raises_on_api_error(self, mock_openai_cls):
        from llm.gemini import GeminiProvider

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception(
            "Gemini unavailable"
        )

        provider = GeminiProvider(api_key="test-key")
        with pytest.raises(Exception, match="Gemini unavailable"):
            provider.invoke(
                messages=[{"role": "user", "content": "hi"}],
                model_id="gemini-2.5-flash-lite",
            )

    @patch("llm.gemini.OpenAI")
    def test_client_created_once(self, mock_openai_cls):
        """Client is reused across invocations (not recreated)."""
        from llm.gemini import GeminiProvider

        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = self._mock_completion()

        provider = GeminiProvider(api_key="test-key")
        provider.invoke(messages=[{"role": "user", "content": "a"}], model_id="m")
        provider.invoke(messages=[{"role": "user", "content": "b"}], model_id="m")

        mock_openai_cls.assert_called_once()

    @patch("llm.gemini.OpenAI")
    def test_tool_calls_round_trip_with_their_signature(self, mock_openai_cls):
        """Parsed with the real SDK types: extra fields must survive the trip."""
        from openai.types.chat import ChatCompletion

        from llm.gemini import GeminiProvider

        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "search_kb", "arguments": '{"query": "hours"}'},
            "extra_content": {"google": {"thought_signature": "sig"}},
        }
        completion = ChatCompletion.model_validate(
            {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [call],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )
        create = mock_openai_cls.return_value.chat.completions.create
        create.return_value = completion
        tools = [{"type": "function", "function": {"name": "search_kb"}}]

        result = GeminiProvider(api_key="k").invoke(
            messages=[], model_id="m", tools=tools
        )

        assert create.call_args[1]["tools"] == tools
        assert result.text == ""
        assert result.tool_calls[0].name == "search_kb"
        assert result.tool_calls[0].arguments == '{"query": "hours"}'
        assert result.tool_calls[0].to_message() == call

    def test_a_call_without_an_id_gets_one(self):
        from openai.types.chat import ChatCompletionMessageFunctionToolCall

        from llm.gemini import _to_tool_call

        call = ChatCompletionMessageFunctionToolCall.model_validate(
            {
                "id": "",
                "type": "function",
                "function": {"name": "search_kb", "arguments": ""},
            }
        )

        result = _to_tool_call(call, position=1)

        assert result.id == result.to_message()["id"] == "call_1"
        assert result.arguments == "{}"
