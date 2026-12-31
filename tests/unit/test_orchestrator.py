"""Tests for the agent orchestrator."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from agent.orchestrator import Orchestrator
from agent.tools.base import ToolResult
from llm.provider import LLMResponse, ModelRole, ToolCall
from state.models import OnboardingPlan, PlanStatus, PlanStep, StepStatus


def _make_plan(**overrides):
    fields = {
        "workspace_id": "W1",
        "user_id": "U1",
        "user_name": "Jane",
        "role": "events",
        "status": PlanStatus.IN_PROGRESS,
        "version": 1,
        "steps": [
            PlanStep(
                id=1, title="Welcome", status=StepStatus.COMPLETED, summary="Done"
            ),
            PlanStep(id=2, title="Team overview", status=StepStatus.IN_PROGRESS),
        ],
        "key_facts": ("2 years experience",),
    }
    return OnboardingPlan(**{**fields, **overrides})


def _says(text: str) -> LLMResponse:
    return LLMResponse(text=text, input_tokens=10, output_tokens=10, model_id="m")


def _calls(*calls: tuple[str, str]) -> LLMResponse:
    return LLMResponse(
        text="",
        input_tokens=10,
        output_tokens=10,
        model_id="m",
        tool_calls=tuple(
            ToolCall(id=f"call_{i}", name=name, arguments=arguments)
            for i, (name, arguments) in enumerate(calls)
        ),
    )


def _tool(name: str, result: ToolResult | None = None, **mock_kwargs) -> MagicMock:
    tool = MagicMock(
        description=f"Does {name}", parameters_schema={"type": "object"}, **mock_kwargs
    )
    tool.name = name
    if result is not None:
        tool.execute.return_value = result
    return tool


def _run(*replies: LLMResponse, tools=(), plan=None, message="hi", **kwargs):
    router = MagicMock(total_cost=0.002, total_output_tokens=40)
    router.invoke.side_effect = list(replies)
    store = MagicMock()
    store.get_plan.return_value = plan
    orch = Orchestrator(
        router=router,
        state_store=store,
        tools={t.name: t for t in tools},
        workspace_id="W1",
        user_id="U1",
        channel_id="C1",
        **kwargs,
    )
    return orch.process_turn(user_message=message), router, store


def _prompts(router: MagicMock, role: ModelRole) -> list[list[dict]]:
    return [
        c.kwargs["messages"]
        for c in router.invoke.call_args_list
        if c.kwargs["role"] == role
    ]


class TestToolCalling:
    def test_answers_without_tools(self):
        response, router, _ = _run(
            _says("Greet them"), _says("Hi Jane!"), plan=_make_plan()
        )

        assert response == "Hi Jane!"
        assert router.invoke.call_count == 2

    def test_the_model_is_told_how_to_call_each_tool(self):
        search = _tool("search_kb")
        search.parameters_schema = {"type": "object", "required": ["query"]}

        _, router, _ = _run(_says(""), _says("Hi"), tools=[search], plan=_make_plan())

        assert router.invoke.call_args_list[0].kwargs["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "search_kb",
                    "description": "Does search_kb",
                    "parameters": {"type": "object", "required": ["query"]},
                },
            }
        ]

    def test_runs_the_tool_and_answers_from_its_result(self):
        found = ToolResult.success(data={"results": [{"text": "Galas in May"}]})
        search = _tool("search_kb", found)

        response, router, _ = _run(
            _calls(("search_kb", '{"query": "events"}')),
            _says("Tell them about the galas"),
            _says("The events team runs galas."),
            tools=[search],
            plan=_make_plan(),
        )

        search.execute.assert_called_once_with(query="events")
        assert response == "The events team runs galas."
        # The second reasoning call sees its own request and the answer to it
        call, answer = _prompts(router, ModelRole.REASONING)[1][-2:]
        assert call["tool_calls"][0]["function"]["name"] == "search_kb"
        assert answer["tool_call_id"] == call["tool_calls"][0]["id"]
        assert "Galas in May" in answer["content"]
        assert "Galas in May" in str(_prompts(router, ModelRole.GENERATION)[0])

    def test_several_tools_in_one_reply(self):
        tools = [_tool(n, ToolResult.success(data={})) for n in ("search_kb", "other")]

        _run(
            _calls(("search_kb", "{}"), ("other", "{}")),
            _says(""),
            _says("Done"),
            tools=tools,
            plan=_make_plan(),
        )

        assert all(t.execute.call_count == 1 for t in tools)

    @pytest.mark.parametrize(
        ("call", "expected"),
        [
            (("rm_rf", "{}"), "Unknown tool"),
            (("search_kb", "{not json"), "not valid JSON"),
            (("search_kb", "[1]"), "must be a JSON object"),
            (("search_kb", '{"bad": 1}'), "failed unexpectedly"),
        ],
    )
    def test_a_bad_call_goes_back_to_the_model_as_an_error(self, call, expected):
        search = _tool("search_kb")
        search.execute.side_effect = TypeError("unexpected argument")

        _, router, _ = _run(
            _calls(call), _says(""), _says("Sorry"), tools=[search], plan=_make_plan()
        )

        assert expected in _prompts(router, ModelRole.REASONING)[1][-1]["content"]
        # The writer sees the failure too, so it can't claim that it worked
        assert "Failed:" in _prompts(router, ModelRole.GENERATION)[0][0]["content"]

    def test_a_model_that_keeps_calling_tools_is_cut_off_and_still_answers(self):
        search = _tool("search_kb", ToolResult.success(data={"results": []}))
        calls = [_calls(("search_kb", "{}"))] * 3

        response, _, _ = _run(
            *calls, _says("Here's what I found"), tools=[search], plan=_make_plan()
        )

        assert response == "Here's what I found"
        assert search.execute.call_count == 3


class TestPlanAndMemory:
    def test_create_plan_is_only_offered_during_intake(self):
        tools = [_tool("create_plan"), _tool("manage_progress"), _tool("search_kb")]

        def offered(plan):
            _, router, _ = _run(_says(""), _says("Hi"), tools=tools, plan=plan)
            schemas = router.invoke.call_args_list[0].kwargs["tools"]
            return {s["function"]["name"] for s in schemas}

        assert offered(None) == {"create_plan", "search_kb"}
        assert offered(_make_plan()) == {"manage_progress", "search_kb"}

    def test_conversation_is_kept_before_there_is_a_plan(self):
        _, _, store = _run(
            _says("Ask for their role"),
            _says("Which team are you joining?"),
            message="hi, I'm new",
            user_name="Jane",
        )

        saved = store.save_plan.call_args[0][0]
        assert (saved.status, saved.user_name) == (PlanStatus.INTAKE, "Jane")
        assert [m["content"] for m in saved.recent_messages] == [
            "hi, I'm new",
            "Which team are you joining?",
        ]

    def test_both_models_see_the_conversation_so_far(self):
        intake = _make_plan(
            status=PlanStatus.INTAKE,
            steps=[],
            recent_messages=({"role": "assistant", "content": "Which team?"},),
        )

        _, router, _ = _run(_says(""), _says("Hi"), plan=intake, message="events")

        for role in ModelRole:
            contents = [m["content"] for m in _prompts(router, role)[0][1:]]
            assert contents == ["Which team?", "events"]

    def test_a_step_completed_this_turn_is_not_overwritten(self):
        """The old plan used to be saved back over the tool's update."""
        plans = {"now": _make_plan()}
        router, store = MagicMock(), MagicMock()
        store.get_plan.side_effect = lambda **_: plans["now"]
        store.save_plan.side_effect = lambda p: plans.update(now=p)
        router.invoke.side_effect = [
            _calls(
                (
                    "manage_progress",
                    json.dumps({"action": "complete_step", "step_id": 2}),
                )
            ),
            _says(""),
            _says("Well done"),
        ]
        from agent.tools.manage_progress import ManageProgressTool

        tool = ManageProgressTool(state_store=store, workspace_id="W1", user_id="U1")
        Orchestrator(
            router=router,
            state_store=store,
            tools={tool.name: tool},
            workspace_id="W1",
            user_id="U1",
            channel_id="C1",
        ).process_turn(user_message="I've met the team")

        assert plans["now"].steps[1].status == StepStatus.COMPLETED
        assert plans["now"].status == PlanStatus.COMPLETED
        assert len(plans["now"].recent_messages) == 2


class TestUsage:
    def test_every_turn_is_counted(self):
        _, _, store = _run(_says(""), _says("Hi"))

        store.increment_usage.assert_called_once_with(
            workspace_id="W1",
            user_id="U1",
            output_tokens=40,
            tool_calls=0,
            estimated_cost=0.002,
        )

    def test_a_failed_turn_is_counted_and_the_error_passed_on(self):
        router, store = MagicMock(), MagicMock()
        router.invoke.side_effect = RuntimeError("model is down")
        orch = Orchestrator(
            router=router,
            state_store=store,
            tools={},
            workspace_id="W1",
            user_id="U1",
            channel_id="C1",
        )

        with pytest.raises(RuntimeError, match="model is down"):
            orch.process_turn(user_message="hi")

        store.increment_usage.assert_called_once()

    def test_unknown_time_zone_does_not_break_the_turn(self):
        assert _run(_says(""), _says("Hi"), time_zone="Mars/Olympus")[0] == "Hi"
