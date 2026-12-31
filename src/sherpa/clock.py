"""Times as people read them."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WORKDAY_STARTS = 9
WORKDAY_ENDS = 17


def zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def spoken(moment: datetime, time_zone: str) -> str:
    """Tuesday, January 12 at 5:30 PM (PST)"""
    local = moment.astimezone(zone(time_zone))
    hour = local.strftime("%I").lstrip("0")
    return f"{local:%A, %B} {local.day} at {hour}:{local:%M %p} ({local.tzname()})"


def is_office_hours(moment: datetime, time_zone: str) -> bool:
    """A weekday between 9 and 5, where the person is."""
    local = moment.astimezone(zone(time_zone))
    return local.weekday() < 5 and WORKDAY_STARTS <= local.hour < WORKDAY_ENDS


def working_days_between(start: datetime, end: datetime, time_zone: str) -> int:
    """How many whole weekdays have gone by."""
    day = start.astimezone(zone(time_zone)) + timedelta(days=1)
    last = end.astimezone(zone(time_zone))
    count = 0
    while day <= last:
        count += day.weekday() < 5
        day += timedelta(days=1)
    return count
