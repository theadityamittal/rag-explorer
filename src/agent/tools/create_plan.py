"""create_plan tool — turns the intake conversation into an onboarding plan."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from agent.planning import DEFAULT_STEPS, parse_steps, start_next_step
from agent.prompts.planner import build_plan_generation_prompt
from agent.tools.base import AgentTool, ToolResult
from agent.tools.manage_progress import plan_to_dict
from llm.provider import ModelRole
from state.models import OnboardingPlan, PlanStatus, PlanStep, StepStatus

if TYPE_CHECKING:
    from llm.router import LLMRouter
    from state.dynamo import DynamoStateStore

logger = logging.getLogger(__name__)

_ATTEMPTS = 2


class CreatePlanTool(AgentTool):
    """Ask the planner model for steps and save them as the volunteer's plan."""

    def __init__(
        self,
        *,
        state_store: DynamoStateStore,
        router: LLMRouter,
        workspace_id: str,
        user_id: str,
        step_tools: set[str],
    ) -> None:
        self._store = state_store
        self._router = router
        self._workspace_id = workspace_id
        self._user_id = user_id
        self._step_tools = step_tools

    @property
    def name(self) -> str:
        return "create_plan"

    @property
    def description(self) -> str:
        return (
            "Create the volunteer's onboarding plan. Call this as soon as you know "
            "their role or team."
        )

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "description": "The role or team the volunteer is joining",
                },
                "key_facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "What else they told you that should shape the plan, like "
                        "experience or preferences"
                    ),
                },
            },
            "required": ["role"],
        }

    def execute(self, **kwargs: Any) -> ToolResult:
        role = str(kwargs.get("role") or "").strip()
        if not role:
            return ToolResult.failure(error="Ask the volunteer for their role first")
        key_facts = [str(f) for f in kwargs.get("key_facts") or []]

        existing: OnboardingPlan | None = self._store.get_plan(
            workspace_id=self._workspace_id, user_id=self._user_id
        )
        if existing and existing.steps:
            return ToolResult.failure(error="This volunteer already has a plan")

        base = existing or OnboardingPlan(
            workspace_id=self._workspace_id,
            user_id=self._user_id,
            user_name="",
            role=role,
            status=PlanStatus.INTAKE,
            version=1,
            steps=[],
        )
        steps = self._generate_steps(
            user_name=base.user_name, role=role, key_facts=key_facts
        )
        plan = replace(
            base,
            role=role,
            status=PlanStatus.IN_PROGRESS,
            steps=start_next_step(steps),
            key_facts=(*base.key_facts, *key_facts),
            updated_at=datetime.now(UTC),
        )
        self._store.save_plan(plan)
        return ToolResult.success(data={"plan": plan_to_dict(plan)})

    def _generate_steps(
        self, *, user_name: str, role: str, key_facts: list[str]
    ) -> list[PlanStep]:
        messages = build_plan_generation_prompt(
            user_name=user_name,
            role=role,
            key_facts=key_facts,
            tools=sorted(self._step_tools),
        )
        for _ in range(_ATTEMPTS):
            reply = self._router.invoke(role=ModelRole.REASONING, messages=messages)
            try:
                steps: list[PlanStep] = parse_steps(reply.text, tools=self._step_tools)
                return steps
            except ValueError as e:
                logger.warning("Planner reply not usable: %s", e)

        logger.error("Using the default plan for %s", self._user_id)
        return [
            PlanStep(
                id=i,
                title=step["title"],
                status=StepStatus.PENDING,
                requires_tool=step["requires_tool"],
            )
            for i, step in enumerate(DEFAULT_STEPS, start=1)
        ]
