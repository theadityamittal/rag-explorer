"""Agent orchestrator — reasoning → tools → generation loop.

One turn answers one message. A cheap model decides which tools to call, using the
API's own tool calling, until it has what it needs or the turn's budget runs out.
Then a better model writes the reply.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agent.prompts.responder import build_response_prompt
from agent.prompts.system import build_system_context
from agent.tools.base import ToolResult
from llm.provider import ModelRole
from middleware.agent.output_validator import validate_output
from middleware.agent.tool_validator import validate_tool_call
from middleware.agent.turn_budget import TurnBudgetEnforcer, TurnBudgetExceededError
from state.models import OnboardingPlan, PlanStatus

if TYPE_CHECKING:
    from agent.tools.base import AgentTool
    from llm.provider import ToolCall
    from llm.router import LLMRouter
    from state.dynamo import DynamoStateStore

logger = logging.getLogger(__name__)

MAX_REASONING_LOOPS = 5
MAX_STORED_MESSAGES = 6


class Orchestrator:
    """Runs the reasoning → tools → generation loop for one turn."""

    def __init__(
        self,
        *,
        router: LLMRouter,
        state_store: DynamoStateStore,
        tools: dict[str, AgentTool],
        workspace_id: str,
        user_id: str,
        channel_id: str,
        budget: TurnBudgetEnforcer | None = None,
        help_contact: str = "",
        time_zone: str = "UTC",
        user_name: str = "",
    ) -> None:
        self._router = router
        self._store = state_store
        self._tools = tools
        self._workspace_id = workspace_id
        self._user_id = user_id
        self._channel_id = channel_id
        self._budget = budget or TurnBudgetEnforcer(
            max_reasoning_calls=3,
            max_generation_calls=1,
            max_tool_calls=4,
            max_output_tokens=5000,
        )
        self._help_contact = help_contact
        self._time_zone = time_zone
        self._user_name = user_name

    def process_turn(self, *, user_message: str) -> str:
        """Process one user message and return the bot's response text."""
        try:
            return self._answer(user_message=user_message)
        finally:
            self._count_usage()

    def _answer(self, *, user_message: str) -> str:
        tool_results, guidance = self._gather(user_message=user_message)

        # Tools may have changed the plan, so the reply is written from a fresh copy
        plan = self._get_plan()
        generation = self._router.invoke(
            role=ModelRole.GENERATION,
            messages=build_response_prompt(
                plan=plan,
                user_message=user_message,
                tool_results=tool_results,
                guidance=guidance,
                help_contact=self._help_contact,
            ),
        )
        self._budget.record_generation_call(output_tokens=generation.output_tokens)
        response_text = validate_output(generation.text)

        self._remember(plan=plan, user_message=user_message, response=response_text)
        return str(response_text)

    def _count_usage(self) -> None:
        """Add this turn to the daily and monthly totals, even if it failed."""
        try:
            self._store.increment_usage(
                workspace_id=self._workspace_id,
                user_id=self._user_id,
                output_tokens=self._router.total_output_tokens,
                tool_calls=self._budget.tool_calls,
                estimated_cost=self._router.total_cost,
            )
        except Exception:
            logger.exception("Could not record usage for %s", self._user_id)

    def _gather(self, *, user_message: str) -> tuple[list[dict[str, Any]], str]:
        """Let the reasoning model call tools. Returns their results and its note."""
        results: list[dict[str, Any]] = []
        exchange: list[dict[str, Any]] = []  # tool calls and answers so far

        try:
            for _ in range(MAX_REASONING_LOOPS):
                self._budget.check_reasoning_budget()
                self._budget.check_token_budget()

                plan = self._get_plan()
                tools = self._tools_for(plan)
                context = build_system_context(
                    plan=plan,
                    user_message=user_message,
                    calendar_enabled="calendar_event" in tools,
                    now=self._now(),
                )
                reasoning = self._router.invoke(
                    role=ModelRole.REASONING,
                    messages=context + exchange,
                    tools=[_tool_schema(tool) for tool in tools.values()],
                )
                self._budget.record_reasoning_call(
                    output_tokens=reasoning.output_tokens
                )

                if not reasoning.tool_calls:
                    return results, reasoning.text

                exchange.append(
                    {
                        "role": "assistant",
                        "content": reasoning.text or None,
                        "tool_calls": [c.to_message() for c in reasoning.tool_calls],
                    }
                )
                for call in reasoning.tool_calls:
                    result = self._run_tool(call, tools)
                    results.append(
                        {
                            "tool": call.name,
                            "ok": result.ok,
                            "data": result.data,
                            "error": result.error,
                        }
                    )
                    exchange.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": json.dumps(
                                result.data if result.ok else {"error": result.error},
                                ensure_ascii=False,
                            ),
                        }
                    )
        except TurnBudgetExceededError as e:
            logger.warning("Turn budget reached, answering with what we have: %s", e)

        return results, ""

    def _run_tool(self, call: ToolCall, tools: dict[str, AgentTool]) -> ToolResult:
        """Run one tool call. Every problem comes back as a result, for the model."""
        try:
            params = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return ToolResult.failure(error="The arguments were not valid JSON")
        if not isinstance(params, dict):
            return ToolResult.failure(error="The arguments must be a JSON object")

        validation = validate_tool_call(
            tool_name=call.name, params=params, available_tools=set(tools)
        )
        if not validation.valid:
            return ToolResult.failure(error=validation.reason)

        try:
            self._budget.check_tool_budget()
        except TurnBudgetExceededError as e:
            return ToolResult.failure(error=f"Not run: {e}")

        self._budget.record_tool_call()
        try:
            return tools[call.name].execute(**params)
        except Exception:
            logger.exception("Tool %s failed", call.name)
            return ToolResult.failure(error=f"{call.name} failed unexpectedly")

    def _tools_for(self, plan: OnboardingPlan | None) -> dict[str, AgentTool]:
        """Offer create_plan until there is a plan, and manage_progress after."""
        hidden = "create_plan" if plan is not None and plan.steps else "manage_progress"
        return {name: tool for name, tool in self._tools.items() if name != hidden}

    def _get_plan(self) -> OnboardingPlan | None:
        return self._store.get_plan(
            workspace_id=self._workspace_id, user_id=self._user_id
        )

    def _now(self) -> datetime:
        try:
            return datetime.now(ZoneInfo(self._time_zone))
        except (ZoneInfoNotFoundError, ValueError):
            return datetime.now(UTC)

    def _remember(
        self, *, plan: OnboardingPlan | None, user_message: str, response: str
    ) -> None:
        """Save the exchange. Without a plan yet, start an intake record for it."""
        plan = plan or OnboardingPlan(
            workspace_id=self._workspace_id,
            user_id=self._user_id,
            user_name=self._user_name,
            role="",
            status=PlanStatus.INTAKE,
            version=1,
            steps=[],
        )
        messages = (
            *plan.recent_messages,
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": response},
        )
        self._store.save_plan(
            replace(
                plan,
                status=plan.status if plan.steps else PlanStatus.INTAKE,
                recent_messages=messages[-MAX_STORED_MESSAGES:],
                updated_at=datetime.now(UTC),
            )
        )


def _tool_schema(tool: AgentTool) -> dict[str, Any]:
    """Describe a tool in the chat completions API's format."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters_schema,
        },
    }
