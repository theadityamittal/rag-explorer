"""Models that turn text into vectors, so that search goes by meaning.

A question and the passage that answers it get vectors that point the same way, in
whichever languages they're written. To add a service, give its class an ``embed``
method like the ones here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from sherpa.ai.model import AIError
from sherpa.ai.providers import PROVIDERS, Choice, choice

if TYPE_CHECKING:
    from sherpa.settings import Settings

OFF = "off"
DEFAULTS = {
    "ollama": "embeddinggemma",
    "gemini": "gemini-embedding-001",
    "openai": "text-embedding-3-small",
}
BATCH = 50  # texts in one request
KEEP_LOADED = "1h"  # Ollama's own default is five minutes


@dataclass(frozen=True)
class Passage:
    title: str
    text: str


class SearchModel(Protocol):
    name: str

    def embed_question(self, text: str, *, timeout: float) -> list[float]: ...

    def embed_passages(self, passages: list[Passage]) -> list[list[float]]: ...


def search_choice(settings: Settings) -> Choice | None:
    """What the settings say. None means that search goes by words alone."""
    provider = settings.search_provider or settings.ai_provider
    if provider == OFF:
        return None
    if settings.search_provider:
        key, address = settings.search_api_key, settings.search_base_url
    else:  # the same service as the chat model, with the same key
        key = settings.search_api_key or settings.ai_api_key
        address = settings.search_base_url or settings.ai_base_url
    model = settings.search_model or DEFAULTS.get(provider, "")
    if not model and provider in PROVIDERS and not settings.search_provider:
        return None  # a service whose search models Sherpa doesn't know
    return choice(provider, model, address, key, settings, prefix="SEARCH")


def search_model(settings: Settings) -> SearchModel | None:
    chosen = search_choice(settings)
    if chosen is None:
        return None
    kinds = {"ollama": _Ollama, "litellm": _LiteLLM}
    return kinds.get(chosen.provider, _OpenAIFormat)(chosen)


class _Embeds:
    """What the services share: how a model wants to be asked."""

    def __init__(self, chosen: Choice) -> None:
        self.name = chosen.name
        self._model = chosen.model
        self._timeout = chosen.timeout
        self._set_up(chosen)

    def embed_question(self, text: str, *, timeout: float) -> list[float]:
        return self._ask([_as_question(self._model, text)], timeout)[0]

    def embed_passages(self, passages: list[Passage]) -> list[list[float]]:
        texts = [_as_passage(self._model, p) for p in passages]
        found: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            found += self._ask(texts[start : start + BATCH], self._timeout)
        return found

    def _ask(self, texts: list[str], timeout: float) -> list[list[float]]:
        found = self._embed(texts, timeout)
        if len(found) != len(texts) or not all(found):
            raise AIError(f"{self.name} didn't send a vector for every text")
        return found

    def _set_up(self, chosen: Choice) -> None:
        raise NotImplementedError

    def _embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        raise NotImplementedError


class _Ollama(_Embeds):
    def _set_up(self, chosen: Choice) -> None:
        self._url = (chosen.base_url or "").rstrip("/").removesuffix("/v1")
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {chosen.api_key}"}
            if chosen.api_key
            else {}
        )

    def _embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        try:
            response = self._http.post(
                f"{self._url}/api/embed",
                json={"model": self._model, "input": texts, "keep_alive": KEEP_LOADED},
                timeout=httpx.Timeout(timeout, connect=min(timeout, 5)),
            )
        except httpx.ConnectError as e:
            raise AIError(
                f"Ollama isn't answering at {self._url}. Is it installed and open?"
            ) from e
        except httpx.TimeoutException as e:
            raise AIError("the search model took too long") from e
        if response.status_code == 404:
            raise AIError(
                f"Ollama doesn't have {self._model} yet. Run: ollama pull {self._model}"
            )
        if response.is_error:
            raise AIError(f"Ollama said: {response.text[:200]}")
        found: list[list[float]] = response.json().get("embeddings") or []
        return found


class _OpenAIFormat(_Embeds):
    def _set_up(self, chosen: Choice) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            api_key=chosen.api_key or "none", base_url=chosen.base_url, max_retries=1
        )
        # Google's gives 3,072 numbers unless asked. 768 find as well, in a quarter
        # of the space
        self._options: dict[str, Any] = (
            {"dimensions": 768} if chosen.provider == "gemini" else {}
        )

    def _embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self._model,
            input=texts,
            timeout=timeout,
            encoding_format="float",
            **self._options,
        )
        return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]


class _LiteLLM(_Embeds):
    def _set_up(self, chosen: Choice) -> None:
        from sherpa.ai.with_litellm import load

        self._embedding = load().embedding
        self._options = {
            "model": chosen.model,
            "api_key": chosen.api_key or None,
            "api_base": chosen.base_url,
        }

    def _embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        response = self._embedding(input=texts, timeout=timeout, **self._options)
        return [d["embedding"] for d in response.data]


# --- How each family of models wants its texts, from its own page ----------------


def _as_question(model: str, text: str) -> str:
    if "embeddinggemma" in model:
        return f"task: search result | query: {text}"
    if "qwen3-embedding" in model.lower():
        return (
            "Instruct: Given a question, find passages of a handbook that answer it\n"
            f"Query:{text}"
        )
    if "nomic-embed" in model:
        return f"search_query: {text}"
    return text


def _as_passage(model: str, passage: Passage) -> str:
    if "embeddinggemma" in model:
        return f"title: {passage.title or 'none'} | text: {passage.text}"
    text = f"{passage.title}\n{passage.text}".strip()
    return f"search_document: {text}" if "nomic-embed" in model else text
