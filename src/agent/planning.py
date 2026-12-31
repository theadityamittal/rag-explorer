"""Turn a planner model's reply into valid plan steps.

The model decides what goes in a plan. Everything that must always hold (step
numbers, one step in progress, finished steps left alone) is decided here.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from state.models import PlanStep, StepStatus

MAX_STEPS = 10

_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")

# Used when the planner's reply can't be read twice in a row
DEFAULT_STEPS: list[dict[str, Any]] = [
    {"title": "Welcome and what the organization does", "requires_tool": "search_kb"},
    {"title": "What your role involves", "requires_tool": "search_kb"},
    {"title": "Key policies", "requires_tool": "search_kb"},
    {"title": "Join your team's channel", "requires_tool": "assign_channel"},
    {"title": "Questions and wrap-up", "requires_tool": None},
]


def parse_steps(text: str, *, tools: set[str]) -> list[PlanStep]:
    """Read a JSON array of steps, all pending and numbered from 1.

    Raises:
        ValueError: If the text isn't a JSON array of titled steps.
    """
    raw = json.loads(_CODE_FENCE.sub("", text.strip()))
    if not isinstance(raw, list) or not raw:
        raise ValueError("expected a non-empty JSON array of steps")

    steps: list[PlanStep] = []
    for item in raw[:MAX_STEPS]:
        title = item.get("title") if isinstance(item, dict) else None
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"step without a title: {item!r}")
        tool = item.get("requires_tool")
        steps.append(
            PlanStep(
                id=len(steps) + 1,
                title=title.strip(),
                status=StepStatus.PENDING,
                requires_tool=tool if tool in tools else None,
            )
        )
    return steps


def start_next_step(steps: list[PlanStep]) -> list[PlanStep]:
    """Put the first pending step in progress, unless one already is."""
    if any(s.status == StepStatus.IN_PROGRESS for s in steps):
        return steps
    for i, step in enumerate(steps):
        if step.status == StepStatus.PENDING:
            started = replace(
                step, status=StepStatus.IN_PROGRESS, started_at=datetime.now(UTC)
            )
            return [*steps[:i], started, *steps[i + 1 :]]
    return steps


def merge_replan(current: list[PlanStep], proposed: list[PlanStep]) -> list[PlanStep]:
    """Replace pending steps with the proposed ones; keep the rest as they were."""
    kept = [s for s in current if s.status != StepStatus.PENDING]
    kept_titles = {s.title.casefold() for s in kept}
    new = [s for s in proposed if s.title.casefold() not in kept_titles]
    merged = [replace(s, id=i) for i, s in enumerate([*kept, *new], start=1)]
    return start_next_step(merged)
