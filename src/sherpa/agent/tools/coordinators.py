"""Tools only coordinators get."""

from __future__ import annotations

from typing import Any

from sherpa.agent.tools.base import Arguments, Tool, ToolError, Turn
from sherpa.report import as_rows


class TeamProgress(Tool):
    name = "team_progress"
    label = "Checking on everyone's progress"
    description = (
        "See where every volunteer is in onboarding: role, step, last activity, "
        "orientation, and who has gone quiet."
    )

    def available(self, turn: Turn) -> bool:
        return turn.is_private and turn.is_coordinator

    def run(self, turn: Turn, arguments: Arguments) -> dict[str, Any]:  # noqa: ARG002
        if not turn.is_coordinator:
            raise ToolError("Only coordinators can see this")
        return {
            "volunteers": as_rows(turn.store.progress(), now=turn.now()),
            "questions_waiting": [
                {"from": f"<@{q.user_id}>", "question": q.text}
                for q in turn.store.open_questions()
            ],
        }
