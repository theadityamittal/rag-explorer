"""Which AI services there are, and how to reach the one in the settings.

To add one that speaks the OpenAI format, add a line to ``PROVIDERS``. For another
format, write a class with a ``reply`` method, like the one in ``ollama.py``. Then run
``sherpa eval`` on it and add the result to ``docs/models.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from sherpa.ai.backup import WithBackup
from sherpa.ai.model import AIError, Model
from sherpa.ai.ollama import Ollama
from sherpa.ai.openai_format import OpenAIFormat
from sherpa.ai.with_litellm import WithLiteLLM
from sherpa.places import HERE, Guarded

if TYPE_CHECKING:
    from sherpa.places import Places
    from sherpa.settings import Settings


@dataclass(frozen=True)
class Provider:
    goes_to: str  # who gets to read the messages
    base_url: str | None = None
    model: str = ""  # used when the settings name none
    needs_key: bool = True
    timeout: float = 60


PROVIDERS = {
    "ollama": Provider(
        goes_to="",
        model="inkling-2-mini",
        needs_key=False,
        timeout=300,
    ),
    "gemini": Provider(
        goes_to="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-3.5-flash-lite",
    ),
    "openai": Provider(goes_to="OpenAI"),
    # Anything else in the same format: set its address
    "compatible": Provider(goes_to="", needs_key=False, timeout=120),
    # Anything LiteLLM knows, with models named its way, like "mistral/..."
    "litellm": Provider(goes_to="", needs_key=False, timeout=120),
}


@dataclass(frozen=True)
class Choice:
    """One model and how to reach it."""

    provider: str
    model: str
    base_url: str | None
    api_key: str
    timeout: float

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"

    @property
    def goes_to(self) -> str:
        if known := PROVIDERS[self.provider].goes_to:
            return known
        return place_of(self.base_url or "") or self.model.split("/")[0]


def place_of(address: str) -> str:
    """Who an address belongs to, in words for people."""
    host = urlparse(address).hostname or ""
    # The last two are names that Docker gives this computer and its neighbor
    if host in ("localhost", "127.0.0.1", "::1", "host.docker.internal", "chroma"):
        return HERE
    return host


def first_choice(settings: Settings) -> Choice:
    return choice(
        settings.ai_provider,
        settings.ai_model,
        settings.ai_base_url,
        settings.ai_api_key,
        settings,
        prefix="AI",
    )


def backup_choice(settings: Settings) -> Choice | None:
    if not settings.backup_ai_provider:
        return None
    return choice(
        settings.backup_ai_provider,
        settings.backup_ai_model,
        settings.backup_ai_base_url,
        settings.backup_ai_api_key,
        settings,
        prefix="BACKUP_AI",
    )


def choice(
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    settings: Settings,
    prefix: str,
) -> Choice:
    known = PROVIDERS.get(provider)
    if known is None:
        raise AIError(f"{prefix}_PROVIDER must be one of: {', '.join(PROVIDERS)}")
    model = model or known.model
    if not model:
        raise AIError(f"{prefix}_MODEL is missing, and {provider} has no default")
    if known.needs_key and not api_key:
        raise AIError(f"{prefix}_API_KEY is missing, and {provider} needs one")
    if provider == "compatible" and not base_url:
        raise AIError(f"{prefix}_BASE_URL is missing: the address of the service")
    if base_url and provider in ("gemini", "openai"):
        # Left over from another provider, it would get this one's key and messages
        raise AIError(f"Remove {prefix}_BASE_URL: {provider} has its own address")
    if provider == "ollama":
        base_url = base_url or settings.ollama_url
    return Choice(
        provider,
        model,
        base_url or known.base_url,
        api_key,
        settings.ai_timeout or known.timeout,
    )


def connect(
    choice: Choice, settings: Settings, *, think: str = "", for_test: bool = False
) -> Model:
    """``for_test`` leaves it to the test to ask again, which waits longer first."""
    if choice.provider == "ollama":
        return Ollama(
            name=choice.name,
            model=choice.model,
            base_url=choice.base_url or "",
            timeout=choice.timeout,
            context=settings.ai_context,
            think=think,
            api_key=choice.api_key,
        )
    # "on" and "off" are Ollama's words. Services have levels, each its own
    think = "" if think in ("on", "off") else think
    if choice.provider == "litellm":
        return WithLiteLLM(
            name=choice.name,
            model=choice.model,
            base_url=choice.base_url,
            api_key=choice.api_key,
            timeout=choice.timeout,
            think=think,
        )
    return OpenAIFormat(
        name=choice.name,
        model=choice.model,
        base_url=choice.base_url,
        api_key=choice.api_key,
        timeout=choice.timeout,
        think=think,
        retries=0 if for_test else 2,
    )


def ai_model(settings: Settings, *, for_test: bool = False) -> Model:
    """The model in the settings, alone, for a test with made-up people."""
    backup_choice(settings)  # not used here, but this says so if it's incomplete
    return connect(
        first_choice(settings), settings, think=settings.ai_think, for_test=for_test
    )


def guarded(
    choice: Choice,
    settings: Settings,
    places: Places,
    *,
    think: str,
    for_test: bool = False,
) -> Model:
    """A model that's only asked once its company is allowed."""
    model = connect(choice, settings, think=think, for_test=for_test)
    return Guarded(model, choice.goes_to, places)


def with_backup(first: Model, settings: Settings, places: Places) -> Model:
    backup = backup_choice(settings)
    if backup is None:
        return first
    goes_to = backup.goes_to
    return WithBackup(
        first, connect(backup, settings), is_allowed=lambda: places.allowed(goes_to)
    )
