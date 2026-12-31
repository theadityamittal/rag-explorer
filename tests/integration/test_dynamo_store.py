"""DynamoStateStore against moto's DynamoDB (the store fixture), which returns Decimals and checks syntax."""

from __future__ import annotations

import json

import pytest

from agent.tools.manage_progress import ManageProgressTool
from state.models import OnboardingPlan, PlanStatus, PlanStep, StepStatus


@pytest.mark.integration
class TestDynamoStore:
    def test_usage_reaches_the_counters_the_budget_guard_reads(self, store):
        for user in ("U1", "U1", "U2"):
            store.increment_usage(workspace_id="W1", user_id=user, estimated_cost=0.25)

        assert store.get_daily_usage_turns(workspace_id="W1", user_id="U1") == 2
        assert store.get_monthly_usage_cost(workspace_id="W1") == 0.75
        assert store.get_monthly_usage_cost(workspace_id="W2") == 0.0

    def test_a_saved_plan_can_be_given_to_the_model(self, store):
        plan = OnboardingPlan(
            workspace_id="W1",
            user_id="U1",
            user_name="Jane",
            role="events",
            status=PlanStatus.IN_PROGRESS,
            version=2,
            steps=[PlanStep(id=1, title="Welcome", status=StepStatus.PENDING)],
        )
        store.save_plan(plan)

        assert store.get_plan(workspace_id="W1", user_id="U1") == plan

        tool = ManageProgressTool(state_store=store, workspace_id="W1", user_id="U1")
        json.dumps(tool.execute(action="get_plan").data)  # Decimal would raise here
