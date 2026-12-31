"""One volunteer and one coordinator, from an empty workspace to a finished plan."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sherpa.models import PersonState
from tests.simulator.world import COORDINATOR

if TYPE_CHECKING:
    from tests.simulator.world import World


def test_from_setup_to_finished_plan(world: World) -> None:
    slack, store = world.slack, world.sherpa.store

    # Nobody who was there already hears anything
    assert not slack.seen_by("UOLD")

    world.set_up()
    said = [m.text for m in slack.seen_by(COORDINATOR)]
    assert any("Saved" in t for t in said)
    assert any("I've read 4 pages" in t for t in said)

    world.join("UANA", "Ana")
    greeting = slack.seen_by("UANA")[0].text
    assert "Hi Ana, welcome to Riverside Food Shelf!" in greeting

    assert "plan is ready" in world.ask("UANA", "I'm joining as a greeter").text
    assert len(store.steps("UANA")) == 6

    answer = world.ask("UANA", "Where can I park my car?")
    assert "library's lot" in answer.text
    assert f"[Visit us]({world.website.url}/visit)" in answer.text
    channel = slack.im("UANA")
    assert (channel, "Looking through the handbook…") in slack.notes
    assert all(not m.thread_ts for m in slack.seen_by("UANA"))  # one conversation

    world.ask("UANA", "Add me to the greeters channel")
    assert "UANA" in slack.members["CGREET"]

    world.ask("UANA", "Book me for orientation")
    assert world.booking("UANA")
    upload = next(iter(slack.uploads.values()))
    assert "BEGIN:VEVENT" in upload["content"]

    for _ in range(6):
        world.ask("UANA", "What's next")
    person = store.person("UANA")
    assert person and person.state == PersonState.FINISHED

    home = str(slack.open_home("UANA"))
    assert "6 of 6 done" in home
    assert "Set up" not in home
