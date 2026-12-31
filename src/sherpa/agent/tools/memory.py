"""Look back at what was said before."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import Field

from sherpa.agent.tools.base import Arguments, Tool, ToolError, Turn
from sherpa.clock import zone
from sherpa.search import best_by_words

logger = logging.getLogger(__name__)

MAX_CHARS = 600  # of one message
MAX_FOUND = 6
READ = 400  # messages, the newest ones


class LookBackArguments(Arguments):
    query: str = Field(
        description="Words that were probably used, in the language you two write in, "
        "with other words for the same thing"
    )


class LookBack(Tool):
    """Slack keeps the conversation, so that's where the older part is read from.

    Nothing of it is saved. What somebody deletes there is gone here too.
    """

    name = "look_back"
    label = "Looking back at our conversation"
    description = (
        "Search the older part of your conversation with this person, from before what "
        "you can see. Use it when they mention something you talked about that isn't "
        "above. For facts about the organization, use search_handbook."
    )
    arguments = LookBackArguments
    outside = True

    def available(self, turn: Turn) -> bool:
        """Only once there's more than the model is shown anyway."""
        return turn.is_private and turn.store.has_older_messages(turn.person.user_id)

    def worth_keeping(self, result: dict[str, Any]) -> dict[str, Any]:
        return {"found": len(result["messages"])}

    def run(self, turn: Turn, arguments: LookBackArguments) -> dict[str, Any]:
        shown_from = turn.store.shown_from(turn.person.user_id)
        try:
            older = turn.slack.conversation(
                turn.person.channel_id,
                after=turn.person.forget_before,
                before=shown_from,
                limit=READ,
            )
        except Exception as e:
            logger.warning("Couldn't read back in Slack: %s", e)
            raise ToolError("Slack didn't let you look back just now") from e
        texts = [m.text for m in older]
        found = best_by_words(texts, arguments.query, MAX_FOUND)
        if not found:  # they may have used other words
            found = turn.search.nearest_texts(texts, arguments.query, MAX_FOUND)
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
                for m in (older[i] for i in sorted(found))
            ],
            "note": "Things may have changed since. The plan, bookings and passages "
            "you're shown are up to date, so go by those where they differ.",
        }
