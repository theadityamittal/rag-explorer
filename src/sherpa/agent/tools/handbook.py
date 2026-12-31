"""Look things up, and ask a person when the answer isn't there."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from sherpa.agent.tools.base import Arguments, Tool, ToolError, Turn
from sherpa.slack import views

MAX_OPEN_QUESTIONS = 5


class SearchArguments(Arguments):
    query: str = Field(
        description="Words to look for. This is a keyword search, so include other "
        "words for the same thing, like 'parking park car garage lot'. Use the "
        "language the handbook is in, whatever language the volunteer writes in."
    )


class SearchHandbook(Tool):
    name = "search_handbook"
    label = "Looking through the handbook"
    description = (
        "Search the organization's website, handbooks and answers its coordinators "
        "have given. Use it before stating any fact about the organization."
    )
    arguments = SearchArguments

    def available(self, turn: Turn) -> bool:  # noqa: ARG002
        return True

    def run(self, turn: Turn, arguments: SearchArguments) -> dict[str, Any]:
        found = turn.store.search(arguments.query)
        if not found:
            return {
                "passages": [],
                "note": "Nothing matches. Try once with other words. If that finds "
                "nothing either, say you don't know.",
            }
        return {
            "passages": [
                {
                    "number": turn.cite(p),
                    "from": p.title + (f", page {p.page}" if p.page else ""),
                    "text": p.text,
                }
                for p in found
            ],
            "note": "These only share words with the search. If none of them answers "
            "the question, try once with other words. After that, you don't know.",
        }


class AskArguments(Arguments):
    question: str = Field(
        min_length=5,
        max_length=500,
        description="The question as the volunteer would ask it ('Can I bring my dog "
        "to a shift?'), complete enough for someone who hasn't seen this conversation. "
        "Leave out their name, which is added, and anything private that isn't needed. Write it in English unless "
        "coordinators here clearly use another language.",
    )


class AskCoordinator(Tool):
    name = "ask_coordinator"
    label = "Passing this to a coordinator"
    description = (
        "Send the volunteer's question or message to a coordinator, a person at the "
        "organization, who answers through you. Use it when the volunteer agrees to "
        "it, or asks for a person, in which case don't make them confirm."
    )
    arguments = AskArguments
    changes = True
    reaches_slack = True

    def available(self, turn: Turn) -> bool:
        return (
            turn.is_private
            and bool(turn.setup.coordinator_id)
            and turn.setup.coordinator_id != turn.person.user_id
        )

    def run(self, turn: Turn, arguments: AskArguments) -> dict[str, Any]:
        waiting = turn.store.open_questions(turn.person.user_id)
        if len(waiting) >= MAX_OPEN_QUESTIONS:
            raise ToolError(
                "They already have five questions waiting for an answer. Tell them "
                "those come first."
            )
        question = turn.store.add_question(
            job_id=turn.job_id, user_id=turn.person.user_id, text=arguments.question
        )
        turn.slack.post_once(
            key=f"question:{question.id}",
            channel=turn.slack.open_dm(turn.setup.coordinator_id),
            text=f"A question from <@{turn.person.user_id}>: {question.text}",
            blocks=views.question_for_coordinator(question),
        )
        return {
            "sent_to": "a coordinator",
            "question": question.text,
            "note": "The answer will reach them in this conversation as soon as there is one.",
        }
