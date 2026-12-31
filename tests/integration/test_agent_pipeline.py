"""Integration test: message → orchestrator → tools → plan, with real tools and storage."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from agent.orchestrator import Orchestrator
from agent.tools.create_plan import CreatePlanTool
from agent.tools.manage_progress import ManageProgressTool
from agent.tools.search_kb import SearchKBTool
from llm.provider import LLMResponse, ToolCall
from llm.router import LLMRouter
from rag.pipeline import RAGPipeline
from rag.vectorstore import SearchResult
from state.models import PlanStatus, StepStatus

PLAN_JSON = json.dumps(
    [
        {"title": "Meet the food bank", "requires_tool": "search_kb"},
        {"title": "Wrap-up", "requires_tool": None},
    ]
)


def _says(text: str) -> LLMResponse:
    return LLMResponse(text=text, input_tokens=100, output_tokens=40, model_id="m")


def _calls(name: str, **arguments) -> LLMResponse:
    call = ToolCall(id="call_1", name=name, arguments=json.dumps(arguments))
    return LLMResponse(
        text="", input_tokens=100, output_tokens=40, model_id="m", tool_calls=(call,)
    )


@pytest.mark.integration
class TestAgentPipeline:
    def test_intake_to_answer_to_finished_step(self, store):
        """Three messages in a row, each one relying on what the last one saved."""
        provider, vectorstore = MagicMock(), MagicMock()
        vectorstore.search.return_value = [
            SearchResult(id="1", score=0.8, text="Shifts start at 9 AM.")
        ]

        def turn(message: str, *replies: LLMResponse) -> str:
            """A new Orchestrator per message, as the worker does."""
            provider.invoke.side_effect = list(replies)
            router = LLMRouter(
                provider=provider, reasoning_model_id="m", generation_model_id="m"
            )
            ids = {"workspace_id": "W1", "user_id": "U1"}
            tools = [
                CreatePlanTool(
                    state_store=store, router=router, step_tools={"search_kb"}, **ids
                ),
                ManageProgressTool(state_store=store, router=router, **ids),
                SearchKBTool(
                    pipeline=RAGPipeline(vectorstore=vectorstore, storage=MagicMock()),
                    workspace_id="W1",
                    min_confidence=0.3,
                ),
            ]
            return Orchestrator(
                router=router,
                state_store=store,
                tools={t.name: t for t in tools},
                channel_id="D1",
                **ids,
            ).process_turn(user_message=message)

        turn("hi", _says("Ask their role"), _says("Which team are you joining?"))
        assert store.get_plan(workspace_id="W1", user_id="U1").steps == []

        turn(
            "the kitchen",
            _calls("create_plan", role="kitchen"),
            _says(PLAN_JSON),
            _says("Share the plan"),
            _says("Here's your plan."),
        )
        plan = store.get_plan(workspace_id="W1", user_id="U1")
        assert (plan.role, plan.status) == ("kitchen", PlanStatus.IN_PROGRESS)
        assert plan.steps[0].status == StepStatus.IN_PROGRESS
        assert len(plan.recent_messages) == 4

        turn(
            "when do shifts start?",
            _calls("search_kb", query="shift start"),
            _calls("manage_progress", action="complete_step", step_id=1),
            _says("9 AM, and the first step is done"),
            _says("Shifts start at 9 AM."),
        )
        plan = store.get_plan(workspace_id="W1", user_id="U1")
        assert [s.status for s in plan.steps] == [
            StepStatus.COMPLETED,
            StepStatus.IN_PROGRESS,
        ]
        assert "Shifts start at 9 AM." in str(provider.invoke.call_args)
        assert store.get_daily_usage_turns(workspace_id="W1", user_id="U1") == 3
        assert store.get_monthly_usage_cost(workspace_id="W1") > 0
