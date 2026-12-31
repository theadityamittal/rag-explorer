"""First contact with a new member, and starting over.

The greeting is fixed text rather than a model call: it costs nothing, it can't go
wrong, and everyone hears the same thing.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from state.models import OnboardingPlan, PlanStatus

if TYPE_CHECKING:
    from slack.client import SlackClient
    from state.dynamo import DynamoStateStore

logger = logging.getLogger(__name__)

# What /sherpa-restart asks the volunteer to type
RESTART_PHRASE = "confirm restart"

_QUESTION = (
    "To put together a plan for you, which role or team are you joining? "
    "If you've volunteered before, tell me a little about that too."
)


def greet_new_member(
    *,
    workspace_id: str,
    user_id: str,
    slack_client: SlackClient,
    state_store: DynamoStateStore,
) -> None:
    """DM someone who just joined, once, and start their intake."""
    record = state_store.get_plan(workspace_id=workspace_id, user_id=user_id)
    if record is not None and record.status != PlanStatus.PENDING_SETUP:
        logger.info("%s was greeted before, not greeting again", user_id)
        return

    name = slack_client.get_user(user_id=user_id).name
    config = state_store.get_workspace_config(workspace_id=workspace_id)
    org = config.team_name if config and config.team_name else "the team"
    _start_intake(
        workspace_id=workspace_id,
        user_id=user_id,
        user_name=name,
        channel_id=slack_client.open_dm(user_id=user_id),
        text=(
            f"Hi{f' {name}' if name else ''}, welcome to {org}! I'm Sherpa, a bot "
            f"that helps new volunteers get started. {_QUESTION}"
        ),
        slack_client=slack_client,
        state_store=state_store,
    )


def restart_onboarding(
    *,
    workspace_id: str,
    user_id: str,
    channel_id: str,
    slack_client: SlackClient,
    state_store: DynamoStateStore,
) -> None:
    """Drop the volunteer's plan and begin intake again."""
    record = state_store.get_plan(workspace_id=workspace_id, user_id=user_id)
    _start_intake(
        workspace_id=workspace_id,
        user_id=user_id,
        user_name=record.user_name if record else "",
        channel_id=channel_id,
        text=f"Done, we're starting over. {_QUESTION}",
        slack_client=slack_client,
        state_store=state_store,
    )


def _start_intake(
    *,
    workspace_id: str,
    user_id: str,
    user_name: str,
    channel_id: str,
    text: str,
    slack_client: SlackClient,
    state_store: DynamoStateStore,
) -> None:
    slack_client.send_message(channel=channel_id, text=text)
    # Saved second: if Slack refuses the message, the retry greets them properly
    state_store.save_plan(
        OnboardingPlan(
            workspace_id=workspace_id,
            user_id=user_id,
            user_name=user_name,
            role="",
            status=PlanStatus.INTAKE,
            version=1,
            steps=[],
            recent_messages=({"role": "assistant", "content": text},),
        )
    )
