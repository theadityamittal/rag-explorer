"""A scripted walk through Sherpa in the terminal. Needs no accounts and no keys.

The agent loop, tools, plan and database are the real ones. Only the model's side is
written down in advance, which is why the volunteer's lines are too.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sherpa.agent.claims import CHECK
from sherpa.ai.model import Reply, ToolCall

Script = list[Reply]


def _call(tool: str, **arguments: Any) -> Reply:
    call = ToolCall(id=f"call-{tool}", name=tool, arguments=json.dumps(arguments))
    return Reply(tool_calls=(call,))


TOUR: list[tuple[str, Script]] = [
    (
        "Hi! I'm going to be a greeter. I'm free on Tuesdays.",
        [
            _call("search_handbook", query="greeter front desk visitors welcome"),
            _call(
                "create_plan",
                role="Greeter",
                steps=[
                    {"title": "What Riverside Food Shelf does"},
                    {"title": "What a greeter does"},
                    {"title": "Key policies"},
                    {"title": "Join the greeters channel", "about": "channel"},
                    {"title": "Book orientation", "about": "orientation"},
                    {"title": "Wrap-up and a quick check"},
                ],
                facts=["Free on Tuesdays"],
            ),
            Reply(
                "Welcome! I've made you a plan: what we do, your role, the key "
                "policies, your channel, orientation and a short wrap-up.\n\nTo start, "
                "Riverside Food Shelf gives groceries to about 400 households a week "
                "[1]. As a greeter you'll welcome visitors at the front desk and check "
                "them in on the tablet [1]. Shall I tell you more about the role?"
            ),
        ],
    ),
    (
        "Got it. Where do I park?",
        [
            _call("complete_step", step=1, note="Knows what the shelf does"),
            _call("search_handbook", query="parking park car lot bus"),
            Reply("You can park for free in the library's lot, right by us [2]."),
        ],
    ),
    (
        "Can I bring my dog to a shift?",
        [
            _call("search_handbook", query="dog dogs pets animals"),
            Reply(
                "I don't know, the handbook doesn't say anything about pets. Shall I "
                "pass that to a coordinator?"
            ),
        ],
    ),
    (
        "Yes please",
        [
            _call(
                "ask_coordinator",
                question="Can a greeter bring their dog to a shift?",
            ),
            Reply("Done, I've asked Dana. You'll hear from me when there's an answer."),
        ],
    ),
    (
        "Add me to my channel and book me for the Tuesday orientation",
        [
            _call("join_channel", channel="greeters"),
            _call("book_orientation", time=1),
            Reply(
                "You're in the greeters channel, and your place at orientation is "
                "booked. The calendar file is above."
            ),
        ],
    ),
]


class ScriptedModel:
    """Plays back replies in order, whatever it's asked."""

    def __init__(self, replies: Script) -> None:
        self._replies = list(replies)
        self.asked: list[dict[str, Any]] = []

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        if messages[0]["content"] == CHECK:
            return Reply("0")  # everything it claims in the script is done
        self.asked.append({"messages": messages, "tools": tools})
        return self._replies.pop(0)


def readable(text: str) -> str:
    """Markdown links as words, for a terminal."""
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
