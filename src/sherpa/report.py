"""How everyone is getting on, for coordinators.

Counted in code, not written by a model, so the numbers are the database's.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from sherpa.clock import spoken, zone
from sherpa.models import PersonProgress, PersonState, StepAbout, StepState

if TYPE_CHECKING:
    from sherpa.places import Use
    from sherpa.store import Store

QUIET_AFTER = timedelta(days=3)
MAX_CHECK_INS = 2


def is_quiet(progress: PersonProgress, now: datetime) -> bool:
    person = progress.person
    if person.state not in (PersonState.INTAKE, PersonState.ONBOARDING):
        return False
    since = person.last_heard_at or person.joined_at
    return since is not None and now - since >= QUIET_AFTER


def as_rows(progress: list[PersonProgress], *, now: datetime) -> list[dict[str, Any]]:
    """One plain record per volunteer."""
    rows = []
    for item in progress:
        person = item.person
        heard = person.last_heard_at
        rows.append(
            {
                "volunteer": f"<@{person.user_id}>",
                "role": person.role or "not known yet",
                "state": person.state.value,
                "steps_done": f"{item.done} of {len(item.steps)}" if item.steps else "",
                "current_step": item.current,
                "last_active": _ago(heard, now, person.time_zone)
                if heard
                else "never wrote",
                "orientation": f"booked for {spoken(item.booked_at, person.time_zone)}"
                if item.booked_at
                else "not booked",
                "gone_quiet": is_quiet(item, now),
            }
        )
    return rows


def weekly_summary(store: Store, *, now: datetime, backup: Use | None = None) -> str:
    """The Monday message."""
    week_ago = now - timedelta(days=7)
    progress = store.progress()
    active = [
        p
        for p in progress
        if p.person.state in (PersonState.INTAKE, PersonState.ONBOARDING)
    ]
    joined = [p for p in progress if (p.person.joined_at or week_ago) > week_ago]
    finished = [p for p in progress if (p.person.finished_at or week_ago) > week_ago]
    questions = store.open_questions()
    good, bad = store.feedback_since(week_ago)
    failed = store.failed_since(week_ago)

    lines = [
        "*Onboarding this week*",
        f"• Joined: {len(joined)}{_names(joined)}",
        f"• Finished: {len(finished)}{_names(finished)}",
        f"• In progress: {len(active)}",
        *(f"    ◦ {_where(p, now)}" for p in active[:20]),
    ]
    unbooked = [
        p
        for p in active
        if p.booked_at is None
        and any(
            s.about == StepAbout.ORIENTATION and s.state != StepState.DONE
            for s in p.steps
        )
    ]
    if unbooked and all(s.is_full for s in store.slots()):
        lines.append(
            f"• *No orientation places left*, and {len(unbooked)} still need one. Add "
            "times with Change setup on my Home tab."
        )
    if questions:
        lines.append(f"• *Questions waiting for an answer*: {len(questions)}")
        lines += [f"    ◦ <@{q.user_id}>: {q.text}" for q in questions[:10]]
    if good or bad:
        lines.append(f"• Answers rated: {good} helpful, {bad} not")
    if backup and (helped := store.answered_by_since(backup.by, week_ago)):
        lines.append(
            f"• The first AI failed, so {backup.what} ({backup.goes_to}) answered "
            f"{helped} message{'' if helped == 1 else 's'}"
        )
    for call in store.unknown_calls_since(week_ago):
        lines.append(
            f"• I couldn't confirm what the plugin {call.server} did for "
            f"<@{call.user_id}> ({call.tool.replace('_', ' ')}). Please check"
        )
    if failed:
        lines.append(f"• Messages I couldn't answer because of an error: {failed}")
    return "\n".join(lines)


def _where(item: PersonProgress, now: datetime) -> str:
    """One line: who, how far, and what needs attention."""
    line = f"<@{item.person.user_id}>"
    if item.steps:
        line += f", {item.done} of {len(item.steps)} steps, on “{item.current}”"
        if item.booked_at is None:
            line += ", no orientation booked"
    else:
        line += ", hasn't picked a role yet"
    return line + (" · *gone quiet*" if is_quiet(item, now) else "")


def _names(items: list[PersonProgress]) -> str:
    if not items:
        return ""
    names = ", ".join(f"<@{p.person.user_id}>" for p in items[:15])
    return f" ({names}{' and more' if len(items) > 15 else ''})"


def _ago(moment: datetime, now: datetime, time_zone: str) -> str:
    """In calendar days, the way people count."""
    here = zone(time_zone)
    days = (now.astimezone(here).date() - moment.astimezone(here).date()).days
    return "today" if days < 1 else "yesterday" if days == 1 else f"{days} days ago"
