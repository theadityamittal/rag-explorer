"""Wait when an AI service says it's had enough requests for now.

Free keys allow a few requests a minute, and the test sends hundreds. A refusal says
nothing about how good the model is, so it must never count as a wrong answer.
"""

from __future__ import annotations

import re
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable

    from sherpa.ai.model import Model, Reply

WAIT = 20.0  # seconds, when the service doesn't say how long
LONGEST_WAIT = 90.0
GIVE_UP_AFTER = 300.0  # of nothing but refusals

_DELAY = re.compile(r"retry(?:delay| in)\W{0,6}(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_DAILY = re.compile(r"per\s?day", re.IGNORECASE)


def status_of(error: Exception) -> int:
    """The HTTP status behind an error, or 0."""
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else 0


def is_unanswered(error: Exception | None) -> bool:
    """Whether the service turned the request away, so the model never saw it."""
    if error is None:
        return False
    status = status_of(error)
    return (
        status in (401, 402, 403, 404, 429)
        or status >= 500
        # Nothing listens there. A timeout is different: the model was too slow
        or isinstance(error, ConnectionError | httpx.ConnectError)
        or type(error).__name__ == "APIConnectionError"
    )


class Patient:
    """A model that waits out a limit on requests. All threads wait together."""

    def __init__(
        self,
        model: Model,
        *,
        tell: Callable[[str], None] = lambda _: None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model = model
        self._tell = tell
        self._sleep = sleep
        self._now = now
        self._lock = threading.Lock()
        self._until = 0.0
        self._refused_since: float | None = None
        self._gave_up: Exception | None = None
        self._mine = threading.local()

    def waited(self) -> float:
        """How long this thread has waited so far, to leave out of its timings."""
        seconds: float = getattr(self._mine, "seconds", 0.0)
        return seconds

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        while True:
            self._wait()
            started = self._now()
            try:
                reply = self._model.reply(messages, tools)
            except Exception as e:
                if status_of(e) != 429:
                    raise
                self._mine.seconds = self.waited() + self._now() - started
                self._refused(e)
                continue
            with self._lock:
                self._refused_since = None
            return reply

    def _wait(self) -> None:
        while True:
            with self._lock:
                if self._gave_up:
                    raise self._gave_up
                left = self._until - self._now()
            if left <= 0:
                return
            self._sleep(left)
            self._mine.seconds = self.waited() + left

    def _refused(self, error: Exception) -> None:
        said = str(error)
        now = self._now()
        with self._lock:
            if self._refused_since is None:
                self._refused_since = now
            if _DAILY.search(said) or now - self._refused_since >= GIVE_UP_AFTER:
                self._gave_up = error
                return
            if self._until > now:  # another thread has just set the wait
                return
            seconds = min(_asked_for(error, said) or WAIT, LONGEST_WAIT)
            self._until = now + seconds
        self._tell(f"(the service limits requests, waiting {seconds:.0f} seconds)")


def _asked_for(error: Exception, said: str) -> float:
    """How many seconds the service asks us to wait, or 0."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    given = str(headers.get("retry-after", ""))
    if re.fullmatch(r"\d+(\.\d+)?", given):
        return float(given)
    found = _DELAY.search(said)
    return float(found[1]) if found else 0.0
