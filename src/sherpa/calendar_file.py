"""Calendar files (.ics) and "add to calendar" links for orientation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import urlencode

if TYPE_CHECKING:
    from sherpa.models import Slot


def calendar_file(
    slot: Slot,
    *,
    user_id: str,
    organization: str,
    now: datetime,
    cancelled: bool = False,
) -> str:
    """One event. A later file for the same booking updates it, because the UID stays."""
    ends_at = slot.starts_at + timedelta(minutes=slot.minutes)
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Sherpa//Volunteer onboarding//EN",
        f"METHOD:{'CANCEL' if cancelled else 'PUBLISH'}",
        "BEGIN:VEVENT",
        f"UID:orientation-{user_id}@sherpa",
        f"SEQUENCE:{int(now.timestamp()) // 60}",  # must grow with every change
        f"DTSTAMP:{_utc(now)}",
        f"DTSTART:{_utc(slot.starts_at)}",
        f"DTEND:{_utc(ends_at)}",
        f"SUMMARY:{_escape(_title(organization))}",
        f"LOCATION:{_escape(slot.place)}",
        f"STATUS:{'CANCELLED' if cancelled else 'CONFIRMED'}",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return "".join(_fold(line) + "\r\n" for line in lines)


def google_calendar_link(slot: Slot, *, organization: str) -> str:
    ends_at = slot.starts_at + timedelta(minutes=slot.minutes)
    return "https://calendar.google.com/calendar/render?" + urlencode(
        {
            "action": "TEMPLATE",
            "text": _title(organization),
            "dates": f"{_utc(slot.starts_at)}/{_utc(ends_at)}",
            "location": slot.place,
        }
    )


def _title(organization: str) -> str:
    return (
        f"{organization} volunteer orientation"
        if organization
        else "Volunteer orientation"
    )


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def _escape(text: str) -> str:
    for old, new in (("\\", "\\\\"), (";", "\\;"), (",", "\\,"), ("\n", "\\n")):
        text = text.replace(old, new)
    return text.replace("\r", "")


def _fold(line: str) -> str:
    """Lines may hold 75 bytes. The rest goes on lines that start with a space."""
    parts: list[str] = []
    current = ""
    for character in line:
        limit = 75 if not parts else 74
        if len((current + character).encode()) > limit:
            parts.append(current)
            current = ""
        current += character
    return "\r\n ".join([*parts, current])
