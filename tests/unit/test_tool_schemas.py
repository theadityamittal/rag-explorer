"""Gemini rejects a whole request when one tool's schema breaks these rules."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from agent.tools.assign_channel import AssignChannelTool
from agent.tools.calendar_event import CalendarEventTool
from agent.tools.create_plan import CreatePlanTool
from agent.tools.manage_progress import ManageProgressTool
from agent.tools.search_kb import SearchKBTool
from agent.tools.send_message import SendMessageTool

IDS = {"workspace_id": "W1", "user_id": "U1"}
TOOLS = [
    AssignChannelTool(slack_client=MagicMock(), user_id="U1", channels={"a": "C1"}),
    CalendarEventTool(
        gcal_client=MagicMock(),
        encryptor=MagicMock(),
        state_store=MagicMock(),
        workspace_id="W1",
    ),
    CreatePlanTool(
        state_store=MagicMock(), router=MagicMock(), step_tools=set(), **IDS
    ),
    ManageProgressTool(state_store=MagicMock(), **IDS),
    SearchKBTool(pipeline=MagicMock(), workspace_id="W1", min_confidence=0.3),
    SendMessageTool(slack_client=MagicMock(), channel_id="C1"),
]


def _check(schema: dict[str, Any], path: str) -> None:
    if schema["type"] == "object":
        assert schema.get("properties"), f"{path}: an object needs properties"
        assert set(schema.get("required", [])) <= set(schema["properties"]), path
        for name, child in schema["properties"].items():
            _check(child, f"{path}.{name}")
    if schema["type"] == "array":
        assert "items" in schema, f"{path}: an array needs items"
        _check(schema["items"], f"{path}[]")
    assert schema.get("enum") != [], f"{path}: an enum can't be empty"


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.name)
def test_schema_is_one_gemini_accepts(tool):
    _check(tool.parameters_schema, tool.name)
