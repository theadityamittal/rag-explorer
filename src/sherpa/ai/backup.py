"""Try a second model when the first one fails."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from sherpa.ai.model import UnreadableCallError

if TYPE_CHECKING:
    from collections.abc import Callable

    from sherpa.ai.model import Model, Reply

logger = logging.getLogger(__name__)

REST = 60.0  # seconds before the first model is tried again after it failed


class WithBackup:
    """Models in order of preference.

    The backup is asked only while a coordinator allows it, because it may send what
    volunteers write to a company that the first model wouldn't.
    """

    def __init__(
        self,
        first: Model,
        backup: Model,
        *,
        is_allowed: Callable[[], bool],
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._first = first
        self._backup = backup
        self._is_allowed = is_allowed
        self._now = now
        self._resting_until = 0.0
        self._lock = threading.Lock()

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        allowed = self._is_allowed()
        with self._lock:
            is_resting = self._now() < self._resting_until
        if allowed and is_resting:
            # Without this, every message would first wait for the same timeout
            return self._backup.reply(messages, tools)
        try:
            return self._first.reply(messages, tools)
        except UnreadableCallError:
            raise  # it's up and running, and the next try will most likely do
        except Exception as e:
            if not self._is_allowed():  # now, because the first may have taken long
                raise
            logger.warning("The first AI model failed, using the backup: %s", e)
            with self._lock:
                self._resting_until = self._now() + REST
            return self._backup.reply(messages, tools)
