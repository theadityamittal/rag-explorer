"""Tests for assign_channel agent tool."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent.tools.assign_channel import AssignChannelTool

CHANNELS = {"events": "C456", "kitchen": "C789"}


class TestAssignChannelTool:
    def test_name(self):
        tool = AssignChannelTool(
            slack_client=MagicMock(), user_id="U123", channels=CHANNELS
        )
        assert tool.name == "assign_channel"

    def test_invites_to_channel(self):
        mock_client = MagicMock()
        mock_client.invite_to_channel.return_value = True
        tool = AssignChannelTool(
            slack_client=mock_client, user_id="U123", channels=CHANNELS
        )

        result = tool.execute(team="events")

        assert result.ok is True
        mock_client.invite_to_channel.assert_called_once_with(
            channel_id="C456", user_id="U123"
        )

    def test_already_in_channel(self):
        """invite_to_channel returns True when already a member — tool reports success."""
        mock_client = MagicMock()
        mock_client.invite_to_channel.return_value = True
        tool = AssignChannelTool(
            slack_client=mock_client, user_id="U123", channels=CHANNELS
        )

        result = tool.execute(team="events")

        assert result.ok is True

    def test_channel_not_found(self):
        from slack_sdk.errors import SlackApiError

        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.data = {"error": "channel_not_found"}
        mock_client.invite_to_channel.side_effect = SlackApiError(
            message="channel_not_found", response=mock_resp
        )
        tool = AssignChannelTool(
            slack_client=mock_client, user_id="U123", channels=CHANNELS
        )

        result = tool.execute(team="events")

        assert result.ok is False
        assert "channel_not_found" in result.error

    def test_only_mapped_teams_can_be_joined(self):
        """The model can't open a channel the admin didn't choose."""
        client = MagicMock()
        tool = AssignChannelTool(slack_client=client, user_id="U1", channels=CHANNELS)

        for team in ("board-private", "C999"):
            result = tool.execute(team=team)
            assert result.ok is False
            assert "events, kitchen" in result.error
        client.invite_to_channel.assert_not_called()
        assert tool.parameters_schema["properties"]["team"]["enum"] == [
            "events",
            "kitchen",
        ]
