"""Things that happen at a time rather than because someone wrote.

Nothing is sent from here. What's due goes in the inbox under a key that names it,
so it happens once, in order with everything else for that person.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from sherpa.clock import WORKDAY_STARTS, is_office_hours, working_days_between, zone
from sherpa.models import PersonState
from sherpa.report import MAX_CHECK_INS, QUIET_AFTER
from sherpa.store import SYSTEM

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from sherpa.models import OrganizationSetup
    from sherpa.store import Store

logger = logging.getLogger(__name__)

REMINDER_LATE_AFTER = timedelta(minutes=30)
ORIENTATION_REMINDER = timedelta(days=1)
QUESTION_WAITS_DAYS = 2
READ_AGAIN_AFTER = timedelta(days=7)
KEEP_BACKUPS = 7


class Scheduler:
    """Looks once a minute at what's due."""

    def __init__(
        self,
        store: Store,
        *,
        now: Callable[[], datetime],
        backup_dir: Path,
        wake: Callable[[], None] = lambda: None,
        each_look: Callable[[], None] = lambda: None,
    ) -> None:
        self._store = store
        self._now = now
        self._backup_dir = backup_dir
        self._wake = wake
        self._each_look = each_look
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _loop(self) -> None:
        while not self._stopping.is_set():
            self.look()
            self._stopping.wait(timeout=60)
        self._store.close()

    def look(self) -> None:
        """Queue whatever is due. One part failing doesn't hold up the others."""
        try:
            self._each_look()
        except Exception:
            logger.exception("Couldn't catch up, will try again in a minute")
        setup = self._store.setup()
        parts: list[Callable[[OrganizationSetup], None]] = [self._housekeeping]
        if setup.done:
            parts += [
                self._reminders,
                self._orientations,
                self._check_ins,
                self._questions,
                self._summary,
                self._website,
            ]
        for part in parts:
            try:
                part(setup)
            except Exception:
                logger.exception("The scheduler's %s failed", part.__name__.strip("_"))
        self._wake()

    def _reminders(self, setup: OrganizationSetup) -> None:  # noqa: ARG002
        for reminder in self._store.due_reminders():
            late = self._now() - reminder.due_at > REMINDER_LATE_AFTER
            with self._store.transaction():
                self._store.add_job(
                    key=f"reminder:{reminder.id}",
                    user_id=reminder.user_id,
                    kind="reminder",
                    payload={
                        "text": reminder.text,
                        "was_due": reminder.due_at.isoformat() if late else "",
                    },
                )
                self._store.close_reminder(reminder.id)

    def _orientations(self, setup: OrganizationSetup) -> None:  # noqa: ARG002
        """The day before orientation. Not for places booked in those last hours."""
        for user_id, slot, booked_at in self._store.bookings_ahead():
            remind_at = slot.starts_at - ORIENTATION_REMINDER
            if booked_at < remind_at <= self._now():
                starts_at = slot.starts_at.isoformat()
                self._store.add_job(
                    key=f"orientation:{user_id}:{slot.id}:{starts_at}",
                    user_id=user_id,
                    kind="orientation_reminder",
                    payload={"starts_at": starts_at},
                )

    def _check_ins(self, setup: OrganizationSetup) -> None:
        if not setup.check_ins:
            return
        now = self._now()
        for person in self._store.people(PersonState.INTAKE, PersonState.ONBOARDING):
            if person.check_ins_off or person.check_ins >= MAX_CHECK_INS:
                continue
            moments = (
                person.last_heard_at,
                person.checked_in_at,
                person.joined_at,
                # A reminder or an answer has just reached them, so leave it a while
                self._store.last_message_at(person.user_id),
            )
            last = max((m for m in moments if m is not None), default=now)
            if now - last >= QUIET_AFTER and is_office_hours(now, person.time_zone):
                self._store.add_job(
                    key=f"check_in:{person.user_id}:{last.isoformat()}",
                    user_id=person.user_id,
                    kind="check_in",
                )

    def _questions(self, setup: OrganizationSetup) -> None:
        zone_name = self._zone_of(setup.coordinator_id)
        now = self._now()
        if not is_office_hours(now, zone_name):
            return
        for question in self._store.open_questions():
            waited = working_days_between(question.created_at, now, zone_name)
            if waited >= QUESTION_WAITS_DAYS:
                self._store.add_job(
                    key=f"question_nudge:{question.id}",
                    user_id=SYSTEM,
                    kind="question_nudge",
                    payload={"question": question.id},
                )

    def _summary(self, setup: OrganizationSetup) -> None:
        """Monday from nine, or later that week if the computer was off."""
        if not setup.weekly_summary:
            return
        zone_name = self._zone_of(setup.coordinator_id)
        now = self._now().astimezone(zone(zone_name))
        monday = (now - timedelta(days=now.weekday())).replace(
            hour=WORKDAY_STARTS, minute=0, second=0, microsecond=0
        )
        set_up_at = datetime.fromisoformat(self._store.get("set_up_at"))
        if set_up_at > monday or not is_office_hours(now, zone_name):
            return
        self._store.add_job(
            key=f"summary:{monday:%Y-%m-%d}",
            user_id=SYSTEM,
            kind="summary",
            payload={"to": setup.coordinator_id},
        )

    def _website(self, setup: OrganizationSetup) -> None:
        """Read the website again once it's been a week."""
        last = self._store.get("website_read_at")
        if not setup.website or last is None:
            return
        if self._now() - datetime.fromisoformat(last) >= READ_AGAIN_AFTER:
            self._store.add_job(
                key=f"website:{last}", user_id=SYSTEM, kind="read_website"
            )

    def _housekeeping(self, setup: OrganizationSetup) -> None:  # noqa: ARG002
        today = f"{self._now():%Y-%m-%d}"
        if self._store.get("cleaned_on") == today:
            return
        self._store.clean_up()
        self._store.back_up(self._backup_dir / f"sherpa-{today}.db")
        for old in sorted(self._backup_dir.glob("sherpa-*.db"))[:-KEEP_BACKUPS]:
            old.unlink()
        week_ago = f"{self._now() - timedelta(days=KEEP_BACKUPS):%Y-%m-%d}"
        for old in self._backup_dir.glob("before-update-*.db"):
            if old.stem[-10:] < week_ago:
                old.unlink()
        for old in self._backup_dir.glob("replaced-*.db"):
            if old.stem.removeprefix("replaced-")[:10] < week_ago:
                old.unlink()
        self._store.set("cleaned_on", today)

    def _zone_of(self, user_id: str) -> str:
        person = self._store.person(user_id)
        return person.time_zone if person else "UTC"
