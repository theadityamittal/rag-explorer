"""Tests for plan creation and the rules in agent.planning."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent.planning import merge_replan, parse_steps, start_next_step
from agent.tools.create_plan import CreatePlanTool
from llm.provider import LLMResponse
from state.models import OnboardingPlan, PlanStatus, PlanStep, StepStatus

GOOD_REPLY = (
    '[{"id": 1, "title": "Meet the food bank", "requires_tool": "search_kb"},'
    ' {"id": 2, "title": "Join events", "requires_tool": "assign_channel"}]'
)


def _intake():
    return OnboardingPlan(
        workspace_id="W1",
        user_id="U1",
        user_name="Jane",
        role="",
        status=PlanStatus.INTAKE,
        version=1,
        steps=[],
        recent_messages=({"role": "assistant", "content": "What's your role?"},),
    )


def _tool(*replies: str, existing=None):
    router, store = MagicMock(), MagicMock()
    router.invoke.side_effect = [
        LLMResponse(text=r, input_tokens=1, output_tokens=1, model_id="m")
        for r in replies
    ]
    store.get_plan.return_value = existing
    tool = CreatePlanTool(
        state_store=store,
        router=router,
        workspace_id="W1",
        user_id="U1",
        step_tools={"search_kb", "assign_channel"},
    )
    return tool, store, router


class TestCreatePlanTool:
    def test_saves_the_plan_and_starts_its_first_step(self):
        tool, store, router = _tool(GOOD_REPLY, existing=_intake())

        result = tool.execute(role="events", key_facts=["Free on Saturdays"])

        assert result.ok
        plan = store.save_plan.call_args[0][0]
        assert plan.status == PlanStatus.IN_PROGRESS
        assert plan.role == "events"
        assert [s.status for s in plan.steps] == [
            StepStatus.IN_PROGRESS,
            StepStatus.PENDING,
        ]
        assert plan.key_facts == ("Free on Saturdays",)
        # What was said during intake stays with the plan
        assert (plan.user_name, len(plan.recent_messages)) == ("Jane", 1)
        # No calendar connected, so the planner isn't offered it
        assert "calendar_event" not in str(router.invoke.call_args)

    def test_reads_a_reply_wrapped_in_a_code_block(self):
        tool, store, _ = _tool(f"```json\n{GOOD_REPLY}\n```", existing=_intake())

        assert tool.execute(role="events").ok
        assert len(store.save_plan.call_args[0][0].steps) == 2

    def test_unreadable_replies_still_give_the_volunteer_a_plan(self):
        tool, store, router = _tool("Sure! Here you go", "[]", existing=None)

        assert tool.execute(role="events").ok
        assert router.invoke.call_count == 2
        assert len(store.save_plan.call_args[0][0].steps) == 5

    def test_needs_a_role(self):
        tool, store, _ = _tool()

        assert not tool.execute(role=" ").ok
        store.save_plan.assert_not_called()

    def test_never_replaces_an_existing_plan(self):
        plan = OnboardingPlan(
            workspace_id="W1",
            user_id="U1",
            user_name="Jane",
            role="events",
            status=PlanStatus.IN_PROGRESS,
            version=1,
            steps=[PlanStep(id=1, title="Welcome", status=StepStatus.IN_PROGRESS)],
        )
        tool, store, _ = _tool(existing=plan)

        assert not tool.execute(role="admin").ok
        store.save_plan.assert_not_called()


class TestPlanningRules:
    @pytest.mark.parametrize("text", ["nope", "{}", "[]", "[1]", '[{"id": 1}]'])
    def test_rejects_replies_that_are_not_steps(self, text):
        with pytest.raises(ValueError):
            parse_steps(text, tools=set())

    def test_unknown_tools_are_dropped_and_steps_renumbered(self):
        steps = parse_steps(
            '[{"id": 7, "title": "A", "requires_tool": "rm_rf"}]', tools={"search_kb"}
        )
        assert (steps[0].id, steps[0].requires_tool) == (1, None)

    def test_replan_cannot_touch_finished_steps(self):
        done = PlanStep(
            id=1, title="Welcome", status=StepStatus.COMPLETED, summary="Loved it"
        )
        pending = PlanStep(id=2, title="Policies", status=StepStatus.PENDING)
        proposed = parse_steps(
            '[{"title": "welcome"}, {"title": "Shadow a shift"}]', tools=set()
        )

        merged = merge_replan([done, pending], proposed)

        assert merged[0] == done
        assert [(s.id, s.title) for s in merged] == [
            (1, "Welcome"),
            (2, "Shadow a shift"),
        ]
        assert merged[1].status == StepStatus.IN_PROGRESS

    def test_only_one_step_is_in_progress(self):
        steps = [
            PlanStep(id=1, title="A", status=StepStatus.IN_PROGRESS),
            PlanStep(id=2, title="B", status=StepStatus.PENDING),
        ]
        assert start_next_step(steps) == steps
