"""Which companies may be sent what people write.

The settings name a provider, and whoever edits them may not be who promised
volunteers where their words go. So a company that's new to this Sherpa gets nothing
until a coordinator allows it in Slack.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sherpa.ai.model import Model, Reply
    from sherpa.ai.providers import Choice
    from sherpa.store import Store

HERE = "this computer"
AI, BACKUP, SEARCH, VECTORS = "AI", "Backup AI", "Search", "Vector store"
NEXT = "New AI"  # in the settings, and not in use until it has passed the test


class HeldError(Exception):
    """The model wasn't asked, because nobody has allowed its company yet."""


@dataclass(frozen=True)
class Use:
    """One thing the settings want to send somewhere."""

    name: str  # one of the five above
    what: str  # the model or the database
    goes_to: str
    by: str = ""  # the name its answers are saved under


class Places:
    def __init__(self, store: Store, uses: list[Use]) -> None:
        self._store = store
        self.uses = uses

    def start(self) -> None:
        """An older database that was already set up keeps what it was doing."""
        if self._store.get("places") is not None or not self._store.setup().done:
            return
        was_on = {AI} | ({BACKUP} if self._store.get("backup_was_allowed") else set())
        self._store.set(
            "places", sorted({u.goes_to for u in self.uses if u.name in was_on})
        )

    def allowed(self, place: str) -> bool:
        return place == HERE or place in self._store.get("places", [])

    def allow(self, *places: str) -> None:
        with self._store.transaction():
            known = set(self._store.get("places", []))
            self._store.set("places", sorted(known | (set(places) - {HERE})))

    def waiting(self) -> dict[str, list[Use]]:
        """Places nobody has allowed, with what they'd be used for."""
        found: dict[str, list[Use]] = {}
        for use in self.uses:
            if not self.allowed(use.goes_to):
                found.setdefault(use.goes_to, []).append(use)
        return found

    def is_held(self) -> bool:
        """Whether messages wait, because no chat model may have them."""
        models = [u for u in self.uses if u.name in (AI, BACKUP)]
        return bool(models) and not any(self.allowed(u.goes_to) for u in models)


class Guarded:
    """A model that's only asked when its company is allowed. There's no way around
    it, whatever the rest of the code does."""

    def __init__(self, model: Model, place: str, places: Places) -> None:
        self._model = model
        self._place = place
        self._places = places

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        if not self._places.allowed(self._place):
            raise HeldError(f"nobody has allowed {self._place} yet")
        return self._model.reply(messages, tools)


def use(name: str, choice: Choice | None) -> list[Use]:
    return [Use(name, choice.model, choice.goes_to, choice.name)] if choice else []
