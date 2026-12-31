"""A made-up food shelf, for trying Sherpa without Slack and for the evals."""

from __future__ import annotations

from datetime import datetime, timedelta
from importlib.resources import files
from typing import TYPE_CHECKING

from sherpa.knowledge.passages import Block, split
from sherpa.models import Channel, OrganizationSetup

if TYPE_CHECKING:
    from sherpa.store import Store

COORDINATOR = "UDANA"
SETUP = OrganizationSetup(
    organization="Riverside Food Shelf",
    website="https://riverside.example",
    coordinator_id=COORDINATOR,
    channels=(
        Channel("CGREET", "greeters", "Front desk shifts and swaps"),
        Channel("CWARE", "warehouse", "Deliveries, sorting and stocking"),
        Channel("CDRIVE", "drivers", "Van schedule and pickups"),
    ),
    done=True,
)


def fill(store: Store, *, now: datetime) -> None:
    """Set up the food shelf: its handbook and two orientation times."""
    store.save_setup(SETUP)
    text = files("sherpa.demo").joinpath("handbook.md").read_text()
    for part in text.split("# ")[1:]:
        title, _, body = part.partition("\n")
        blocks = [
            Block(title, is_heading=True),
            *(Block(line) for line in body.splitlines()),
        ]
        store.save_source(
            kind="website",
            name=title,
            title=title,
            url=f"{SETUP.website}/{title.lower().replace(' ', '-')}",
            passages=[(p, None) for p in split(blocks)],
        )
    day = now + timedelta(days=7 - now.weekday())  # next Monday
    for offset, hour in ((1, 17), (5, 10)):
        store.add_slot(
            starts_at=(day + timedelta(days=offset)).replace(
                hour=hour, minute=30, second=0, microsecond=0
            ),
            minutes=60,
            place="210 Mill Street, green door",
            capacity=8,
        )
