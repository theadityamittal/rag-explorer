"""Channels, orientation, introductions and reminders."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from pydantic import Field
from slack_sdk.errors import SlackClientError

from sherpa import planning
from sherpa.agent.tools.base import Arguments, Tool, ToolError, Turn
from sherpa.agent.tools.plan import describe, save_plan
from sherpa.calendar_file import calendar_file, google_calendar_link
from sherpa.clock import spoken, zone
from sherpa.models import StepAbout
from sherpa.slack import views
from sherpa.store import NotAvailableError

if TYPE_CHECKING:
    from sherpa.models import Channel, Slot

logger = logging.getLogger(__name__)

MAX_REMINDERS = 10


class ChannelArguments(Arguments):
    channel: str = Field(description="The channel's name")


def _find_channel(turn: Turn, name: str) -> Channel:
    """Only channels a coordinator chose in setup can be reached."""
    channel = turn.setup.channel(name)
    if channel is None:
        names = ", ".join(c.name for c in turn.setup.channels)
        raise ToolError(f"Not one of the channels on offer: {names}")
    return channel


def _is_onboarding(turn: Turn) -> bool:
    """Coordinators only get a volunteer's tools once they try out a plan themselves.
    Otherwise "book Ana for Tuesday" could book the coordinator."""
    return not turn.is_coordinator or bool(turn.store.steps(turn.person.user_id))


def _tick(turn: Turn, about: StepAbout, note: str = "") -> dict[str, Any]:
    """Finish the step this was about, so the plan never lags behind what happened."""
    steps = turn.store.steps(turn.person.user_id)
    if not steps:
        return {}
    with turn.store.transaction():
        steps = planning.tick(steps, about, note)
        save_plan(turn, steps)
    return {"plan": describe(steps)}


def _with_channel_names(schema: dict[str, Any], turn: Turn) -> dict[str, Any]:
    properties = schema["function"]["parameters"]["properties"]
    properties["channel"]["enum"] = [c.name for c in turn.setup.channels]
    return schema


class JoinChannel(Tool):
    name = "join_channel"
    label = "Adding you to the channel"
    description = "Add the volunteer to one of the organization's Slack channels."
    arguments = ChannelArguments
    changes = True
    reaches_slack = True

    def available(self, turn: Turn) -> bool:
        return turn.is_private and bool(turn.setup.channels)

    def schema(self, turn: Turn) -> dict[str, Any]:
        return _with_channel_names(super().schema(turn), turn)

    def run(self, turn: Turn, arguments: ChannelArguments) -> dict[str, Any]:
        channel = _find_channel(turn, arguments.channel)
        # Adding someone who's already in is fine, so this can safely run again
        turn.slack.add_to_channel(channel=channel.id, user_id=turn.person.user_id)
        return {"added_to": f"#{channel.name}", **_tick(turn, StepAbout.CHANNEL)}


class IntroductionArguments(ChannelArguments):
    text: str = Field(
        max_length=600,
        description="Two or three friendly sentences, written as the volunteer "
        "speaking, using only what they've told you",
    )


class DraftIntroduction(Tool):
    name = "draft_introduction"
    label = "Drafting your introduction"
    description = (
        "Show the volunteer a short introduction for a channel, with buttons to post "
        "it or not. Nothing is posted until they press the button."
    )
    arguments = IntroductionArguments
    changes = True
    reaches_slack = True

    def available(self, turn: Turn) -> bool:
        return (
            turn.is_private
            and bool(turn.setup.channels)
            and _is_onboarding(turn)
            and not turn.store.has_introduced(turn.person.user_id)
        )

    def schema(self, turn: Turn) -> dict[str, Any]:
        return _with_channel_names(super().schema(turn), turn)

    def run(self, turn: Turn, arguments: IntroductionArguments) -> dict[str, Any]:
        channel = _find_channel(turn, arguments.channel)
        draft_id = turn.store.add_introduction(
            user_id=turn.person.user_id, channel_id=channel.id, text=arguments.text
        )
        turn.slack.post_once(
            key=f"draft:{draft_id}",
            channel=turn.person.channel_id,
            thread_ts=turn.thread_ts,
            text=f"A draft introduction for #{channel.name}: {arguments.text}",
            blocks=views.introduction_draft(draft_id, channel, arguments.text),
        )
        return {
            "status": "The draft is on their screen with a button called 'Post it'. "
            "It isn't posted yet. Don't repeat its words."
        }


class BookArguments(Arguments):
    time: int = Field(description="The number of the orientation time")


class BookOrientation(Tool):
    name = "book_orientation"
    label = "Booking your orientation"
    description = (
        "Book the volunteer on one of the orientation times listed in your "
        "instructions and send them a calendar file. Booking another time moves them. "
        "Only book a time they chose."
    )
    arguments = BookArguments
    changes = True
    reaches_slack = True

    def available(self, turn: Turn) -> bool:
        return (
            turn.is_private
            and _is_onboarding(turn)
            and any(not s.is_full for s in turn.store.slots())
        )

    def run(self, turn: Turn, arguments: BookArguments) -> dict[str, Any]:
        try:
            slot = turn.store.book(user_id=turn.person.user_id, slot_id=arguments.time)
        except NotAvailableError as e:
            raise ToolError(str(e)) from e
        try:
            send_calendar_file(turn, slot)
            note = "The calendar file has been sent. The link is for Google Calendar."
        except (SlackClientError, OSError) as e:
            logger.warning("The calendar file didn't go out: %s", e)
            note = "The calendar file couldn't be sent, so give them the link."
        return {
            "booked": spoken(slot.starts_at, turn.person.time_zone),
            "minutes": slot.minutes,
            "place": slot.place,
            "add_to_google_calendar": google_calendar_link(
                slot, organization=turn.setup.organization
            ),
            "note": note,
            **_tick(turn, StepAbout.ORIENTATION),
        }


def send_calendar_file(turn: Turn, slot: Slot) -> None:
    turn.slack.send_file(
        channel=turn.person.channel_id,
        thread_ts=turn.thread_ts,
        filename="orientation.ics",
        content=calendar_file(
            slot,
            user_id=turn.person.user_id,
            organization=turn.setup.organization,
            now=turn.now(),
        ),
        title="Orientation, for your calendar",
    )


class CancelOrientation(Tool):
    name = "cancel_orientation"
    label = "Cancelling your orientation"
    description = "Give up the volunteer's place at orientation, when they ask to."
    changes = True

    def available(self, turn: Turn) -> bool:
        booking = turn.store.booking(turn.person.user_id)
        return (
            turn.is_private and booking is not None and booking.starts_at > turn.now()
        )

    def run(self, turn: Turn, arguments: Arguments) -> dict[str, Any]:  # noqa: ARG002
        if not turn.store.cancel_booking(turn.person.user_id):
            raise ToolError("They have no booking")
        steps = planning.reopen(
            turn.store.steps(turn.person.user_id), StepAbout.ORIENTATION
        )
        save_plan(turn, steps)
        return {
            "cancelled": True,
            "note": "They need to delete it from their calendar.",
            "plan": describe(steps),
        }


class ReminderArguments(Arguments):
    text: str = Field(max_length=200, description="What to remind them of")
    at: datetime = Field(
        description="When, in the volunteer's own time, like 2027-01-12T09:00"
    )


class SetReminder(Tool):
    name = "set_reminder"
    label = "Setting a reminder"
    description = "Send the volunteer a reminder later, at a time they asked for."
    arguments = ReminderArguments
    changes = True

    def run(self, turn: Turn, arguments: ReminderArguments) -> dict[str, Any]:
        due = arguments.at
        if due.tzinfo is None:
            due = due.replace(tzinfo=zone(turn.person.time_zone))
        if due <= turn.now():
            raise ToolError("That time has passed. Ask which day they mean.")
        if due > turn.now() + timedelta(days=180):
            raise ToolError("Reminders can be up to six months ahead.")
        if len(turn.store.reminders(turn.person.user_id)) >= MAX_REMINDERS:
            raise ToolError("They already have ten reminders waiting.")
        turn.store.add_reminder(
            user_id=turn.person.user_id, text=arguments.text, due_at=due
        )
        return {"reminder": arguments.text, "at": spoken(due, turn.person.time_zone)}


class CancelReminderArguments(Arguments):
    reminder: int = Field(description="The reminder's number in your instructions")


class CancelReminder(Tool):
    name = "cancel_reminder"
    label = "Cancelling a reminder"
    description = (
        "Cancel one of the volunteer's reminders. To change one, cancel it and set a "
        "new one."
    )
    arguments = CancelReminderArguments
    changes = True

    def available(self, turn: Turn) -> bool:
        return turn.is_private and bool(turn.store.reminders(turn.person.user_id))

    def run(self, turn: Turn, arguments: CancelReminderArguments) -> dict[str, Any]:
        if not turn.store.cancel_reminder(
            arguments.reminder, user_id=turn.person.user_id
        ):
            raise ToolError("They have no reminder with that number")
        return {"cancelled": True}
