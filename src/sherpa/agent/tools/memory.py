"""Look back at what was said before."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from sherpa.agent.tools.base import Arguments, Tool, Turn
from sherpa.clock import zone

MAX_CHARS = 600  # of one message


class LookBackArguments(Arguments):
    query: str = Field(
        description="Words that were probably used, in the language you two write in, "
        "with other words for the same thing"
    )


class LookBack(Tool):
    name = "look_back"
    label = "Looking back at our conversation"
    description = (
        "Search the older part of your conversation with this person, from before what "
        "you can see. Use it when they mention something you talked about that isn't "
        "above. For facts about the organization, use search_handbook."
    )
    arguments = LookBackArguments

    def available(self, turn: Turn) -> bool:
        """Only once there's more than the model is shown anyway."""
        return turn.is_private and turn.store.has_older_messages(turn.person.user_id)

    def run(self, turn: Turn, arguments: LookBackArguments) -> dict[str, Any]:
        found = turn.store.search_messages(turn.person.user_id, arguments.query)
        if not found:
            return {
                "messages": [],
                "note": "Nothing matches. Try once with other words. After that, say "
                "you can't find it.",
            }
        local = zone(turn.person.time_zone)
        return {
            "messages": [
                {
                    "on": f"{m.at.astimezone(local):%A, %B %d, %Y}",
                    "who": "you" if m.role == "assistant" else "them",
                    "text": m.text[:MAX_CHARS],
                }
                for m in found
            ],
            "note": "Things may have changed since. The plan, bookings and passages "
            "you're shown are up to date, so go by those where they differ.",
        }
