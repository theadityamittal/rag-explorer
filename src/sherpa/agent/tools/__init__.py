"""Every tool the agent has."""

from __future__ import annotations

from sherpa.agent.tools.base import Tool, ToolError, Turn
from sherpa.agent.tools.coordinators import TeamProgress
from sherpa.agent.tools.handbook import AskCoordinator, SearchHandbook
from sherpa.agent.tools.memory import LookBack
from sherpa.agent.tools.people import (
    BookOrientation,
    CancelOrientation,
    CancelReminder,
    DraftIntroduction,
    JoinChannel,
    SetReminder,
)
from sherpa.agent.tools.plan import ChangePlan, CompleteStep, CreatePlan, Remember

ALL_TOOLS: tuple[Tool, ...] = (
    SearchHandbook(),
    LookBack(),
    AskCoordinator(),
    CreatePlan(),
    CompleteStep(),
    ChangePlan(),
    Remember(),
    JoinChannel(),
    DraftIntroduction(),
    BookOrientation(),
    CancelOrientation(),
    SetReminder(),
    CancelReminder(),
    TeamProgress(),
)

__all__ = ["ALL_TOOLS", "Tool", "ToolError", "Turn"]
