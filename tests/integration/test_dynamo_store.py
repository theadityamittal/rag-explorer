"""DynamoStateStore against moto's DynamoDB, which returns Decimals and checks syntax."""

from __future__ import annotations

import json

import boto3
import pytest
from moto import mock_aws

from agent.tools.manage_progress import ManageProgressTool
from state.dynamo import DynamoStateStore
from state.models import OnboardingPlan, PlanStatus, PlanStep, StepStatus


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        table = boto3.resource("dynamodb").create_table(
            TableName="sherpa",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "pk", "AttributeType": "S"},
                {"AttributeName": "sk", "AttributeType": "S"},
            ],
        )
        yield DynamoStateStore(table=table)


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
