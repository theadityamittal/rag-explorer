"""Find out what happened while Sherpa was off.

Slack doesn't keep events for an app that isn't connected. So on every start this
looks at who has joined and what was written, and puts it in the inbox. Anything
already there is recognized by its key.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING

from slack_sdk.errors import SlackApiError

from sherpa.models import PersonState
from sherpa.slack.events import message_job

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from sherpa.slack.client import Slack
    from sherpa.store import Store

logger = logging.getLogger(__name__)

LOOK_BACK = timedelta(days=7)
OVERLAP = timedelta(minutes=10)


def catch_up(store: Store, slack: Slack, *, now: Callable[[], datetime]) -> None:
    """Queue what was missed. The first run only records who's already here."""
    started = now()
    _find_new_members(store, slack, now=started)
    _find_missed_messages(store, slack, now=started)
    store.set("caught_up_at", started.timestamp())


def _find_new_members(store: Store, slack: Slack, *, now: datetime) -> None:
    is_first_run = store.get("first_started") is None
    joined = 0
    for user in slack.members():
        if not user.is_person or store.person(user.user_id):
            continue
        store.add_person(
            user.user_id,
            name=user.name,
            time_zone=user.time_zone,
            state=PersonState.EXISTING,
        )
        if not is_first_run:
            store.add_job(
                key=f"greet:{user.user_id}", user_id=user.user_id, kind="greet"
            )
            joined += 1
    if is_first_run:
        store.set("first_started", now.timestamp())
    if joined:
        logger.info("%d people joined while I was off", joined)


def _find_missed_messages(store: Store, slack: Slack, *, now: datetime) -> None:
    """Look at everything since the last time this ran.

    Not since the last message that arrived: one can go missing and the next come
    through, and then the first would never be found.
    """
    last = store.get("caught_up_at")
    if last is None:
        return
    since = max(float(last) - OVERLAP.total_seconds(), (now - LOOK_BACK).timestamp())
    since = max(since, float(store.get("first_started")))

    missed = 0
    for channel, user_id in slack.direct_messages():
        try:
            messages = slack.messages_since(channel, f"{since:.6f}")
        except SlackApiError as e:
            logger.warning("Could not look at one conversation: %s", e)
            continue
        for message in messages:
            job = message_job({"channel": channel, "user": user_id, **message})
            if job and store.add_job(**job):
                missed += 1
    if missed:
        logger.info("%d messages came in while I was off", missed)
