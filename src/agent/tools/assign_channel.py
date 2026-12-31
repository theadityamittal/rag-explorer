"""assign_channel tool — adds the volunteer to their team's Slack channel."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from agent.tools.base import AgentTool, ToolResult

if TYPE_CHECKING:
    from slack.client import SlackClient

logger = logging.getLogger(__name__)


class AssignChannelTool(AgentTool):
    """Add the volunteer to a team's channel. Idempotent.

    Only the channels the admin mapped to teams during setup can be used, so a
    volunteer can't talk the bot into opening any other channel for them.
    """

    def __init__(
        self, *, slack_client: SlackClient, user_id: str, channels: dict[str, str]
    ) -> None:
        self._slack_client = slack_client
        self._user_id = user_id
        self._channels = channels

    @property
    def name(self) -> str:
        return "assign_channel"

    @property
    def description(self) -> str:
        return "Add the volunteer to their team's Slack channel."

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "team": {
                    "type": "string",
                    "enum": sorted(self._channels),
                    "description": "The team whose channel they should join",
                }
            },
            "required": ["team"],
        }

    def execute(self, **kwargs: Any) -> ToolResult:
        team = kwargs.get("team", "")
        channel_id = self._channels.get(team)
        if channel_id is None:
            return ToolResult.failure(
                error=f"Unknown team {team!r}. Teams: {', '.join(sorted(self._channels))}"
            )
        try:
            self._slack_client.invite_to_channel(
                channel_id=channel_id, user_id=self._user_id
            )
            return ToolResult.success(
                data={"channel": f"<#{channel_id}>", "added": True}
            )
        except Exception as e:
            error_msg = str(e)
            logger.exception("assign_channel failed for %s", channel_id)
            return ToolResult.failure(error=f"Channel assignment failed: {error_msg}")
