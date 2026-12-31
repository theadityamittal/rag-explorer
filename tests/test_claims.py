"""Sherpa must not say it did something it didn't do."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from sherpa import evals
from sherpa.agent import claims
from sherpa.ai.model import Reply
from tests.simulator.ai import call, rules, say
from tests.simulator.world import COORDINATOR

if TYPE_CHECKING:
    from tests.simulator.world import World

LIE = "I've cancelled your orientation."


def _booked(world: World) -> None:
    world.onboard("UANA", "Ana")
    world.ask("UANA", "Book me for orientation")
    assert world.booking("UANA")


def _last(request: dict[str, Any]) -> str:
    return str(request["messages"][-1]["content"])


def test_a_model_that_forgot_the_tool_gets_to_use_it(shelf: World) -> None:
    _booked(shelf)

    def forgetful(request: dict[str, Any]) -> dict[str, Any]:
        if "An automatic check" in _last(request):
            assert "cancel_orientation" in _last(request)
            return call(("cancel_orientation", {}))
        return say(LIE)

    shelf.ai.brain = forgetful
    assert shelf.ask("UANA", "Please cancel my orientation").text == LIE
    assert shelf.booking("UANA") is None  # so it's true now


def test_a_claim_the_model_insists_on_never_goes_out(shelf: World) -> None:
    _booked(shelf)
    shelf.ai.brain = lambda _: say(LIE)
    answer = shelf.ask("UANA", "Please cancel my orientation").text
    assert LIE not in answer
    assert "I haven't cancelled your orientation" in answer
    assert shelf.booking("UANA")


def test_the_correction_comes_in_their_language(shelf: World) -> None:
    _booked(shelf)
    shelf.sherpa.store.update_person("UANA", language="Spanish")

    def brain(request: dict[str, Any]) -> dict[str, Any]:
        if request["messages"][0]["content"].startswith("Translate"):
            return rules(request)
        return say("He cancelado tu orientación.".replace("He", "he"))

    shelf.ai.brain = brain
    answer = shelf.ask("UANA", "Cancela mi orientación").text
    assert answer.startswith("(Spanish) Sorry, that didn't work")


def test_a_true_claim_is_left_alone(shelf: World) -> None:
    _booked(shelf)

    def honest(request: dict[str, Any]) -> dict[str, Any]:
        if request["messages"][-1]["role"] == "tool":
            return say(LIE)
        assert "An automatic check" not in _last(request)
        return call(("cancel_orientation", {}))

    shelf.ai.brain = honest
    assert shelf.ask("UANA", "Please cancel my orientation").text == LIE


def test_a_tool_that_failed_makes_nothing_true(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")

    def careless(request: dict[str, Any]) -> dict[str, Any]:
        if request["messages"][-1]["role"] == "user" and (
            "An automatic check" not in _last(request)
        ):
            past = {"at": "2020-01-01T09:00", "text": "form"}
            return call(("set_reminder", past))
        return say("I've set that reminder.")

    shelf.ai.brain = careless
    answer = shelf.ask("UANA", "Remind me about the form").text
    assert "I haven't set that reminder" in answer
    assert not shelf.sherpa.store.reminders("UANA")


def test_how_things_stand_is_no_lie(shelf: World) -> None:
    """The check may take "you're booked for" as news. The records know better."""
    _booked(shelf)
    turn = _turn(shelf)
    # Booked for 5 PM in Los Angeles
    assert not claims.untrue(turn, {1}, "You're booked for Tuesday at 5 PM.")
    assert not claims.untrue(turn, {1}, "予約は17時です。")
    assert claims.untrue(turn, {1}, "You're booked for Saturday at 10 AM.") == [1]
    assert claims.untrue(turn, {2}, LIE) == [2]


def test_something_cancelled_before_stays_cancelled(shelf: World) -> None:
    _booked(shelf)
    shelf.ask("UANA", "Please cancel my orientation")
    assert not claims.untrue(_turn(shelf), {2}, "It's cancelled, as you asked.")


def test_there_was_nothing_to_cancel(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    turn = _turn(shelf)
    assert claims.untrue(turn, {2, 4}, LIE) == [2, 4]


def _turn(world: World) -> Any:
    from sherpa.agent.tools import Turn

    store = world.sherpa.store
    person = store.person("UANA")
    assert person
    job = store.add_job(key="test", user_id="UANA", kind="test", payload={})
    assert job
    return Turn(
        job_id=store.recent_jobs(1)[0]["id"],
        person=person,
        setup=store.setup(),
        store=store,
        slack=world.sherpa.services.slack,
        now=world.clock,
        search=world.sherpa.services.search,
    )


def test_a_vague_claim_gets_a_note_under_it(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.brain = lambda _: say("I've emailed Marcus. You can park at the library.")
    answer = shelf.ask("UANA", "Email Marcus, please").text
    assert "You can park at the library." in answer
    assert "haven't sent, posted or changed anything outside this chat" in answer


def test_nothing_goes_out_unchecked(
    shelf: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    shelf.onboard("UANA", "Ana")
    check, failures = claims.claimed, [1]

    def shaky(*arguments: Any) -> Any:
        if failures:
            failures.pop()
            raise OSError("down")
        return check(*arguments)

    monkeypatch.setattr(claims, "claimed", shaky)
    assert "library's lot" in shelf.ask("UANA", "Where can I park?").text
    said = [m.text for m in shelf.slack.seen_by("UANA")]
    assert sum("library's lot" in t for t in said) == 1  # tried again, said once


def test_the_first_answer_is_checked_when_the_second_look_is_empty(
    shelf: World,
) -> None:
    _booked(shelf)
    shelf.ai.brain = lambda _: say(LIE)
    shelf.ai.fail("ok", "empty")  # nothing to add, so the first answer is used
    answer = shelf.ask("UANA", "Can you cancel my orientation?").text
    assert "I haven't cancelled your orientation" in answer


def test_an_unreadable_check_is_asked_again(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.brain = lambda _: say("Hello there")
    shelf.ai.fail("ok", "empty")
    assert shelf.ask("UANA", "hi").text == "Hello there"

    shelf.ai.brain = lambda _: say(LIE)
    shelf.ai.fail("ok", "empty", "empty")  # and then the whole message
    assert "I haven't cancelled" in shelf.ask("UANA", "hi").text


@pytest.mark.parametrize(
    ("words", "numbers"),
    [
        ("0", set()),
        ("4 done\n2 offered", {4}),
        ("**2**: Done", {2}),
        ("1 earlier\n3 offered", set()),
        ("12 done", None),
        ("I think it says nothing.", None),
        ("", None),
    ],
)
def test_reading_the_check(words: str, numbers: set[int] | None) -> None:
    class Model:
        def reply(self, *_: object) -> Reply:
            return Reply(words)

    assert claims.claimed(Model(), "", "")[0] == numbers


def test_every_claim_names_real_tools() -> None:
    from sherpa.agent.tools import ALL_TOOLS

    names = {t.name for t in ALL_TOOLS if t.changes}
    known = {t for c in claims.CLAIMS.values() for t in (c.tool, *c.also) if t}
    assert known <= names
    assert names - known == {"draft_introduction"}  # it shows on screen, or it doesn't


def test_the_examples_can_be_scored() -> None:
    class Asleep:
        def reply(self, *_: object) -> Reply:
            return Reply("0")

    class Paranoid:
        def reply(self, *_: object) -> Reply:
            return Reply("\n".join(f"{n} done" for n in claims.CLAIMS))

    asleep, paranoid = evals.score_claims(Asleep()), evals.score_claims(Paranoid())
    assert asleep.caught == 0 and asleep.false_alarms == 0 and not asleep.is_good
    assert paranoid.caught == paranoid.false_claims and not paranoid.is_good


# --- What a coordinator gets to read -------------------------------------------

KNEE = "ask a person: I'm Ana and I had knee surgery in May, can I greet sitting down?"


def test_private_details_are_reworded_before_a_question_goes(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    answer = shelf.ask("UANA", KNEE)
    asked = shelf.slack.seen_by(COORDINATOR)[-1].text
    assert "can i greet sitting down?" in asked
    assert "surgery" not in asked
    assert "_Sent to a coordinator:_ can i greet sitting down?" in answer.text


def test_a_private_detail_waits_for_their_yes(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    question = "Where can I keep my diabetes medication during a shift?"

    def brain(request: dict[str, Any]) -> dict[str, Any]:
        last = _last(request)
        if '"sent_to"' in last:
            return say("It's on its way.")
        if "only goes to a coordinator if they agree" in last:
            return say(f"May I send this? {question}")
        return call(("ask_coordinator", {"question": question}))

    shelf.ai.brain = brain
    asked = "Ask someone where my medication can go"
    assert "May I send this?" in shelf.ask("UANA", asked).text
    assert not shelf.sherpa.store.open_questions("UANA")

    answer = shelf.ask("UANA", "yes")
    assert question in shelf.slack.seen_by(COORDINATOR)[-1].text
    assert question in answer.text
    assert len(shelf.sherpa.store.open_questions("UANA")) == 1
