"""Tests for the first message to a new member, and for starting over."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent.greeting import greet_new_member, restart_onboarding
from slack.client import SlackUser
from state.models import OnboardingPlan, PlanStatus, WorkspaceConfig


def _record(status: PlanStatus) -> OnboardingPlan:
    return OnboardingPlan(
        workspace_id="W1",
        user_id="U1",
        user_name="Jane",
        role="",
        status=status,
        version=1,
        steps=[],
    )


def _greet(record: OnboardingPlan | None, *, slack_error: Exception | None = None):
    slack, store = MagicMock(), MagicMock()
    slack.get_user.return_value = SlackUser(name="Jane")
    slack.open_dm.return_value = "D1"
    slack.send_message.side_effect = slack_error
    store.get_plan.return_value = record
    store.get_workspace_config.return_value = WorkspaceConfig(
        workspace_id="W1", team_name="City Food Bank", bot_user_id="B1"
    )
    ids = {"workspace_id": "W1", "user_id": "U1"}
    try:
        greet_new_member(slack_client=slack, state_store=store, **ids)
    except RuntimeError:
        assert slack_error is not None
    return slack, store


class TestGreeting:
    @pytest.mark.parametrize("record", [None, _record(PlanStatus.PENDING_SETUP)])
    def test_new_members_get_a_dm_and_an_intake_record(self, record):
        slack, store = _greet(record)

        sent = slack.send_message.call_args.kwargs
        assert sent["channel"] == "D1"
        assert "Hi Jane, welcome to City Food Bank!" in sent["text"]
        saved = store.save_plan.call_args[0][0]
        assert (saved.status, saved.user_name) == (PlanStatus.INTAKE, "Jane")
        # The model has to know what it already asked
        assert saved.recent_messages[0]["content"] == sent["text"]

    def test_nobody_is_greeted_twice(self):
        slack, store = _greet(_record(PlanStatus.IN_PROGRESS))

        slack.send_message.assert_not_called()
        store.save_plan.assert_not_called()

    def test_an_undelivered_greeting_is_not_recorded(self):
        """So the retry greets them instead of skipping them."""
        _, store = _greet(None, slack_error=RuntimeError("Slack is down"))

        store.save_plan.assert_not_called()


def test_restart_clears_the_plan_but_keeps_the_name():
    slack, store = MagicMock(), MagicMock()
    store.get_plan.return_value = _record(PlanStatus.COMPLETED)

    restart_onboarding(
        workspace_id="W1",
        user_id="U1",
        channel_id="D1",
        slack_client=slack,
        state_store=store,
    )

    saved = store.save_plan.call_args[0][0]
    assert (saved.status, saved.user_name) == (PlanStatus.INTAKE, "Jane")
    assert "starting over" in slack.send_message.call_args.kwargs["text"]
