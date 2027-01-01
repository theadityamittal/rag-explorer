"""Wait when an AI service says it's had enough requests for now.

Free keys allow a few requests a minute, and the test sends hundreds. A refusal says
nothing about how good the model is, so it must never count as a wrong answer. Refused
requests may count toward the limit too, so after the first one the test slows down to
what the service let through in the last minute.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable

    from sherpa.ai.model import Model, Reply

MINUTE = 60.0
WAIT = 20.0  # seconds, when the service doesn't say how long
LONGEST_WAIT = 90.0
LONGEST_GAP = 30.0  # seconds between two requests, once it has slowed down
HICCUPS = (2.0, 8.0)  # seconds before asking again after an error of the service
GIVE_UP_AFTER = 300.0  # of nothing but refusals

_DELAY = re.compile(r"retry(?:delay| in)\W{0,6}(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_DAILY = re.compile(r"per\s?day", re.IGNORECASE)


def status_of(error: Exception) -> int:
    """The HTTP status behind an error, or 0."""
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else 0


def what_it_said(error: Exception) -> str:
    """All of it. Google's reason is a list, which the client keeps out of the error's
    own words."""
    body = getattr(error, "body", None)
    return f"{error} {body}" if body else str(error)


def in_words(error: Exception) -> str:
    """The sentence in it that's meant for people."""
    said = what_it_said(error)
    found = re.search(r"""['"]message['"]: (['"])(.+?)\1[,}]""", said, re.DOTALL)
    words = found[2] if found else said
    return " ".join(words.replace("\\n", " ").split())[:300]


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
        or isinstance(error.__cause__, httpx.ConnectError)  # as Ollama's is
        or type(error).__name__ == "APIConnectionError"
    )


def will_pass(error: Exception | None) -> bool:
    """A limit ends, and so does an outage. A wrong key has to be put right first."""
    if error is None or not is_unanswered(error):
        return False
    status = status_of(error)
    return status == 429 or status >= 500 or not status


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
        self._next = 0.0  # when the next request has its turn
        self._rest_until = 0.0  # which the service asked for
        self._gap = 0.0  # between two requests
        self._let_through: deque[float] = deque()  # in the last minute
        self._refused_since: float | None = None
        self._gave_up: Exception | None = None
        self._unanswered: Exception | None = None
        self._mine = threading.local()

    @property
    def refusal(self) -> Exception | None:
        """Why something stayed unanswered, if anything did."""
        return self._gave_up or self._unanswered

    def waited(self) -> float:
        """How long this thread has waited so far, to leave out of its timings."""
        seconds: float = getattr(self._mine, "seconds", 0.0)
        return seconds

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        hiccups = iter(HICCUPS)
        while True:
            self._wait()
            started = self._now()
            try:
                reply = self._model.reply(messages, tools)
            except Exception as e:
                status = status_of(e)
                if status == 429:
                    self._refused(e)
                elif will_pass(e) and (seconds := next(hiccups, None)):
                    self._pause(seconds)
                else:
                    if is_unanswered(e):
                        self._left(e)
                    raise
                self._mine.seconds = self.waited() + self._now() - started
                continue
            with self._lock:
                self._refused_since = None
                self._let_through.append(started)
            return reply

    def _left(self, error: Exception) -> None:
        """Leave a question unanswered, and all of them if nothing gets an answer."""
        now = self._now()
        with self._lock:
            self._unanswered = error
            if self._refused_since is None:
                self._refused_since = now
            if now - self._refused_since >= GIVE_UP_AFTER:
                self._gave_up = error

    def _pause(self, seconds: float) -> None:
        self._sleep(seconds)

    def _wait(self) -> None:
        """Take a turn. Each one is a gap after the one before."""
        while True:
            with self._lock:
                if self._gave_up:
                    raise self._gave_up
                now = self._now()
                turn = max(self._next, self._rest_until, now)
                self._next = turn + self._gap
            if turn <= now:
                return
            self._pause(turn - now)
            self._mine.seconds = self.waited() + turn - now
            with self._lock:
                # Another thread may have been refused meanwhile
                if not self._gave_up and self._rest_until <= turn:
                    return

    def _refused(self, error: Exception) -> None:
        said = what_it_said(error)
        now = self._now()
        with self._lock:
            if self._refused_since is None:
                self._refused_since = now
            if _DAILY.search(said) or now - self._refused_since >= GIVE_UP_AFTER:
                self._gave_up = error
                return
            if self._rest_until > now:  # another thread has just set the wait
                longer = now + min(_asked_for(error, said), LONGEST_WAIT)
                self._rest_until = max(self._rest_until, longer)
                return
            while self._let_through and self._let_through[0] < now - MINUTE:
                self._let_through.popleft()
            # A little slower than what went through, and slower again if that's refused
            pace = MINUTE / max(1, len(self._let_through)) * 1.1
            self._gap = min(max(pace, self._gap * 1.5), LONGEST_GAP)
            # The limit is most likely per minute, so wait for the burst to be over
            burst = MINUTE - (now - self._let_through[0]) if self._let_through else 0
            seconds = _asked_for(error, said) or max(WAIT, burst + 1)
            seconds = min(seconds, LONGEST_WAIT)
            self._rest_until = now + seconds
            self._next = 0.0  # all who wait take a new turn
        self._tell(
            f"(the service limits requests, waiting {seconds:.0f} seconds, then "
            f"{self._gap:.0f} seconds between two)"
        )


def _asked_for(error: Exception, said: str) -> float:
    """How many seconds the service asks us to wait, or 0."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    given = str(headers.get("retry-after", ""))
    if re.fullmatch(r"\d+(\.\d+)?", given):
        return float(given)
    found = _DELAY.search(said)
    return float(found[1]) if found else 0.0
