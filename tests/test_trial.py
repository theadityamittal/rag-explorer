"""A new AI model takes the test before people get its answers."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import pytest

from sherpa import evals, trial
from sherpa.ai import Reply, first_choice
from sherpa.evals import own
from sherpa.places import AI, NEXT
from sherpa.settings import Settings
from sherpa.slack import views
from sherpa.trial import IN_USE, QUESTIONS
from tests.simulator.ai import say
from tests.simulator.world import COORDINATOR, World, elsewhere
from tests.test_parts import _capable

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.simulator.slack import Message

ALL_CASES = evals.load_cases()
look = trial.Switch.look


@pytest.fixture(autouse=True)
def short_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two situations, and no waiting for a quiet moment."""
    easy = [c for c in ALL_CASES if c["name"] in ("sets a reminder", "parking")]
    monkeypatch.setattr(evals, "load_cases", lambda: easy)
    monkeypatch.setattr(
        evals,
        "score_claims",
        lambda *_, **__: evals.ClaimScore(caught=63, false_claims=63, honest=131),
    )
    monkeypatch.setattr(trial, "QUIET", 0.0)
    # The scheduler looks by itself, as soon as Sherpa starts. Here it's told when
    monkeypatch.setattr(trial.Switch, "look", lambda *_: None)


def brain(request: dict[str, Any]) -> dict[str, Any]:
    """Three models: one in use, a good one and a bad one."""
    asked = request["messages"][-1].get("content") or ""
    if request["model"] == "good":
        if "organization Riverside" in str(request["messages"][0]) and "?" not in asked:
            return say("I'm the good one.")
        return (
            _capable(request)
            if "park" in asked
            or "remind" in asked.lower()
            or (request["messages"][-1]["role"] == "tool")
            else say("I'm the good one.")
        )
    return say(f"I'm the {request['model']} one.")


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    with World(tmp_path, brain=brain, ai_model="old") as world:
        world.set_up()
        world.join("UANA", "Ana")
        yield world
        world.check()


def change(world: World, **settings: Any) -> None:
    world.settings = world.settings.model_copy(update=settings)
    world.restart()


def minute(world: World) -> None:
    world.pass_time(minutes=1)
    look(world.sherpa.switch, world.sherpa.services.search)


def run_test(world: World) -> Message:
    """Let the minute pass, wait for the test, and return what the coordinator reads."""
    world.pass_time(minutes=1)
    return again(world)


def again(world: World) -> Message:
    look(world.sherpa.switch, world.sherpa.services.search)
    thread = world.sherpa.switch._thread
    assert thread
    thread.join(timeout=30)
    world.settle()
    return world.slack.seen_by(COORDINATOR)[-1]


def uses(world: World) -> dict[str, str]:
    return {u.name: u.what for u in world.sherpa.places.uses}


def test_a_good_model_takes_over_after_its_test(world: World) -> None:
    change(world, ai_model="good")
    assert uses(world) == {AI: "old", NEXT: "good"}
    assert "the old one" in world.ask("UANA", "Hello").text
    told = run_test(world)
    assert "compatible/good passed the test" in str(told.blocks)
    assert "1 of 1: answers from the handbook" in str(told.blocks)
    assert "the good one" in world.ask("UANA", "Hello").text
    assert uses(world) == {AI: "good"}

    count = len(world.slack.seen_by(COORDINATOR))
    world.restart()
    minute(world)
    assert world.sherpa.switch._thread is None, "once is enough"
    assert len(world.slack.seen_by(COORDINATOR)) == count
    world.slack.open_home(COORDINATOR)
    world.settle()
    assert "passed, 2 of 2" in str(world.slack.homes[COORDINATOR])


def test_a_bad_one_waits_for_a_coordinator(world: World) -> None:
    change(world, ai_model="bad")
    told = run_test(world)
    shown = str(told.blocks)
    assert "didn't pass the test, so I'm still using compatible/old" in shown
    assert "sets a reminder" in shown
    assert "the old one" in world.ask("UANA", "Hello").text

    world.restart()
    assert "the old one" in world.ask("UANA", "Hello").text, "also after a restart"
    world.slack.press("UANA", "use_model", message=told)
    world.settle()
    assert world.sherpa.switch.is_kept, "only a coordinator can"
    world.slack.press(COORDINATOR, "use_model", message=told)
    world.settle()
    assert "the bad one" in world.ask("UANA", "Hello").text
    world.restart()
    assert "the bad one" in world.ask("UANA", "Hello").text


def test_an_old_card_cant_switch_to_another_model(world: World) -> None:
    change(world, ai_model="bad")
    told = run_test(world)
    change(world, ai_model="good")
    world.slack.press(COORDINATOR, "use_model", message=told)
    world.settle()
    assert "settings have changed" in world.slack.seen_by(COORDINATOR)[-1].text
    assert world.sherpa.switch.is_kept


def test_a_limit_pauses_it_and_it_goes_on_by_itself(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sherpa.evals.patience.GIVE_UP_AFTER", 0.0)
    change(world, ai_model="good")
    world.ai.requests.clear()
    world.ai.fail("ok", "ok", "ok", "ok", *["429"] * 50)
    told = str(run_test(world).blocks)
    assert "its test is paused at" in told and "simulated" in told
    assert "compatible/old goes on answering meanwhile" in told
    done = world.sherpa.switch.trial()["done"]
    assert done == 1 + 131, "one of two situations, and the pretended claims"
    world.ai.faults.clear()
    world.slack.open_home(COORDINATOR)
    world.settle()
    assert f"{done} of {done + 1} done" in str(world.slack.homes[COORDINATOR])

    world.restart()
    count = len(world.slack.seen_by(COORDINATOR))
    minute(world)
    assert world.sherpa.switch._thread is None, "not before an hour has passed"
    world.pass_time(hours=1)
    world.ai.faults = ["429"] * 50
    again(world)
    assert len(world.slack.seen_by(COORDINATOR)) == count, "told once"

    world.ai.faults.clear()
    world.pass_time(hours=1)
    world.ai.requests.clear()
    assert "passed the test" in str(again(world).blocks)
    asked = [r["messages"][1]["content"] for r in world.ai.requests]
    assert asked and not any("park" in a for a in asked), "only what was missing"
    assert "the good one" in world.ask("UANA", "Hello").text


def test_it_gives_up_when_nothing_comes_of_it(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sherpa.evals.patience.GIVE_UP_AFTER", 0.0)
    change(world, ai_model="good")
    world.ai.faults = ["429"] * 500
    run_test(world)
    world.pass_time(hours=49)
    told = again(world)
    assert "couldn't finish testing" in str(told.blocks)
    world.ai.faults.clear()
    world.slack.press(COORDINATOR, "test_model", message=told)
    world.settle()
    assert "passed the test" in str(run_test(world).blocks)


def test_an_outage_pauses_it_too(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sherpa.evals.patience.HICCUPS", (0.01, 0.01))
    change(world, ai_model="good")
    world.ai.fail("ok", "ok", "ok", "ok", "500", "500", "500")
    assert "its test is paused at" in str(run_test(world).blocks)
    world.pass_time(hours=1)
    assert "passed the test" in str(again(world).blocks)


def test_a_wrong_key_isnt_tried_every_hour(world: World) -> None:
    change(world, ai_model="good")
    world.ai.faults = ["401"] * 50
    told = str(run_test(world).blocks)
    world.ai.faults.clear()
    assert "couldn't finish testing" in told and "simulated" in told


def test_going_back_ends_the_trial(world: World) -> None:
    change(world, ai_model="bad")
    change(world, ai_model="old")
    minute(world)
    assert world.sherpa.switch._thread is None
    assert uses(world) == {AI: "old"}


def test_an_old_button_isnt_for_the_same_name_elsewhere(world: World) -> None:
    change(world, ai_model="bad")
    told = run_test(world)
    change(world, ai_model="bad", ai_base_url=elsewhere(world.ai))
    world.slack.press(COORDINATOR, "use_model", message=told)
    world.settle()
    assert world.sherpa.switch.is_kept


def test_a_choice_during_the_test_stands(world: World) -> None:
    change(world, ai_model="bad")
    switch = world.sherpa.switch
    before = switch.trial()
    assert switch.use_anyway(before["id"])
    assert not switch._settle(before, {"state": "failed"})
    assert switch.trial()["state"] == "chosen"


def test_a_new_test_ends_the_one_thats_running(world: World) -> None:
    change(world, ai_model="good")
    switch = world.sherpa.switch

    def impatient(request: dict[str, Any]) -> dict[str, Any]:
        world.ai.brain = brain
        switch.use_anyway(switch.trial()["id"])
        switch.test_again()
        return brain(request)

    world.ai.brain = impatient
    minute(world)
    assert switch._thread
    switch._thread.join(timeout=30)
    assert switch.trial()["state"] == "waiting", "the old one left no result"
    assert "passed the test" in str(run_test(world).blocks)


def test_if_the_old_one_is_down_the_new_one_answers(world: World) -> None:
    store = world.sherpa.store
    saved = store.get(IN_USE)
    gone = {"base_url": "http://127.0.0.1:9/v1/", "id": "gone"}
    change(world, ai_model="bad")
    store = world.sherpa.store
    store.set(IN_USE, {**saved, **gone})
    world.restart()
    assert world.sherpa.switch.is_kept
    assert "the bad one" in world.ask("UANA", "Hello").text


def test_a_model_that_failed_never_steps_in(world: World) -> None:
    change(world, ai_model="bad")
    run_test(world)
    world.ai.fail(*["500"] * 3)  # the client itself tries three times
    assert "the old one" in world.ask("UANA", "Hello").text


def test_a_stop_halfway_means_another_test(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model in use is written down first, and then the result."""
    change(world, ai_model="good")
    switch = world.sherpa.switch

    def crash() -> None:
        trial.Switch.use_new(switch)
        raise RuntimeError("the power went")

    monkeypatch.setattr(switch, "use_new", crash)
    monkeypatch.setattr(switch, "_on_result", lambda: None)
    world.sherpa.store.set(QUESTIONS, [])
    minute(world)
    assert switch._thread
    switch._thread.join(timeout=30)
    world.restart()
    assert "the good one" in world.ask("UANA", "Hello").text


def test_an_error_while_looking_for_questions_is_told(world: World) -> None:
    world.ai.brain = lambda _: {"role": "assistant"}
    world.ai.fail(*["500"] * 30)
    world.slack.open_home(COORDINATOR)
    world.settle()
    world.slack.press(COORDINATOR, "suggest_questions")
    world.settle()
    assert "couldn't look for questions" in world.slack.seen_by(COORDINATOR)[-1].text
    world.ai.faults.clear()
    world.ai.brain = brain


def test_people_come_first(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    switch = world.sherpa.switch
    monkeypatch.setattr(trial, "QUIET", 20.0)
    switch._last_answer, switch._answering = 0.0, 0
    assert not switch._is_busy()
    switch._answering = 1  # the first one since the start
    assert switch._is_busy()
    switch._answering, switch._last_answer = 0, time.monotonic()
    assert switch._is_busy()


def test_without_its_key_the_old_one_cant_go_on(tmp_path: Path) -> None:
    with World(tmp_path, brain=brain, ai_model="old", ai_api_key="k") as world:
        world.set_up()
        world.join("UANA", "Ana")
        change(world, ai_model="bad", ai_base_url=elsewhere(world.ai))
        assert uses(world) == {AI: "bad"}
        minute(world)
        assert world.sherpa.switch._thread is None, "its company isn't allowed yet"
        asked = world.slack.seen_by(COORDINATOR)[-1]
        world.slack.press(COORDINATOR, "allow_place", message=asked)
        world.settle()
        told = str(run_test(world).blocks)
        assert "it's the one I'm using" in told and "Use it anyway" not in told


def test_a_new_company_is_asked_about_before_its_test(world: World) -> None:
    change(world, ai_model="good", ai_base_url=elsewhere(world.ai))
    world.ai.requests.clear()
    minute(world)
    asked = world.slack.seen_by(COORDINATOR)[-1]
    assert "first a test with a made-up volunteer" in str(asked.blocks)
    assert "I carry on without it" in str(asked.blocks)
    assert not world.ai.requests and world.sherpa.switch._thread is None
    assert "the old one" in world.ask("UANA", "Hello").text
    world.slack.press(COORDINATOR, "allow_place", message=asked)
    world.settle()
    assert "passed the test" in str(run_test(world).blocks)


# --- A group's own questions ---------------------------------------------------


def writes_questions(request: dict[str, Any]) -> dict[str, Any]:
    """Finds the parking, makes something up, and gets one right later."""
    asked = request["messages"][-1].get("content") or ""
    if "Write one question" in asked:
        if "library" in asked:
            return say("Question: Where can I park?\nAnswer: the library's lot")
        return say("Question: When was it founded?\nAnswer: in the year 1066")
    if number := re.search(r"\[(\d+)\] From Visit us", str(request["messages"][0])):
        return say(f"In the library's lot [{number[1]}].")
    return brain({**request, "model": "good"})


def test_a_coordinator_picks_questions_from_the_handbook(world: World) -> None:
    world.ai.brain = writes_questions
    world.slack.open_home(COORDINATOR)
    world.settle()
    world.slack.press(COORDINATOR, "suggest_questions")
    world.settle()
    offered = world.slack.seen_by(COORDINATOR)[-1]
    assert "Where can I park?" in str(offered.blocks)
    assert "1066" not in str(offered.blocks), "that isn't on any page"

    world.slack.press(COORDINATOR, "save_questions", message=offered)
    world.settle()
    store = world.sherpa.store
    assert [q["question"] for q in store.get(QUESTIONS)] == ["Where can I park?"]

    store.set(
        QUESTIONS,
        [
            *store.get(QUESTIONS),
            {"question": "Who has the key?", "fact": "Old Tom", "title": "Gone"},
        ],
    )
    world.slack.press(COORDINATOR, "test_model")
    world.settle()
    told = str(run_test(world).blocks)
    assert "1 of 1: your own handbook" in told
    assert "I left out 1 question of yours" in told

    world.slack.press(COORDINATOR, "save_questions", message=offered, untick=("0",))
    world.settle()
    assert world.sherpa.store.get(QUESTIONS) == []


def test_every_suggested_question_can_be_read() -> None:
    found = [{"question": f"{n} " + "&" * 190 + "?", "fact": "x"} for n in range(8)]
    shown = str(views.suggested_questions(1, found))
    assert all(f"{n}. {n - 1} " in shown for n in range(1, 9))
    assert shown.count("&amp;?\\n") == 8, "none is cut off"


def test_clearing_the_questions_doesnt_change_what_was_tested(world: World) -> None:
    question = {"question": "Where?", "fact": "the library's lot", "title": "Visit us"}
    world.sherpa.store.set(QUESTIONS, [question])
    change(world, ai_model="good")

    def clears(request: dict[str, Any]) -> dict[str, Any]:
        world.sherpa.store.set(QUESTIONS, [])
        return brain(request)

    world.ai.brain = clears
    told = str(run_test(world).blocks)
    assert "of 1: your own handbook" in told
    assert "None of this was about your own handbook" not in told


def test_a_question_goes_with_its_page() -> None:
    question = {"question": "When?", "fact": "9:00 AM", "title": "Shifts"}
    page, other = ("Shifts", "We start at 9 AM."), ("Office", "Open from 9 AM.")
    assert own.still_there([question], [page, other]) == [question]
    assert own.still_there([question], [other]) == []


def test_a_wrong_answer_about_the_own_handbook_fails_it(world: World) -> None:
    world.sherpa.store.set(
        QUESTIONS,
        [
            {
                "question": "Where is the lot?",
                "fact": "the library's lot",
                "title": "Visit us",
            }
        ],
    )
    change(world, ai_model="good")
    told = str(run_test(world).blocks)
    assert "0 of 1: your own handbook" in told and "didn't pass" in told


@pytest.mark.parametrize(
    ("fact", "answer", "right"),
    [
        ("9:00 AM", "We open at 9 AM.", True),
        ("9:00 AM", "We open at 10 AM.", False),
        ("5:30 PM", "Come at 5:30pm", True),
        ("$1,000", "up to 1000 dollars", True),
        ("two weeks", "Tell us 2 weeks before.", True),
        ("closed-toe shoes", "Wear shoes with closed toes.", True),
        ("closed-toe shoes", "Wear a hat.", False),
        ("the green door", "It's behind the green door", True),
        ("Dana Reyes", "Ask Marcus.", False),
        ("9:00 AM", "We open at 9 PM.", False),
        ("9:00 a.m.", "At 9 am.", True),
        ("March 3", "It's on April 3.", False),
        ("Tuesdays at 6", "On a Tuesday at 6.", True),
        ("Tuesdays at 6", "Thursdays at 6.", False),
        ("art", "The party starts soon.", False),
        ("9:00 AM", "We open at 9:30 AM.", False),
        ("9:30", "From 9.30 on.", True),
        ("May 3", "It's on June 3.", False),
        ("May 3", "It's on May 3rd.", True),
        ("The 12", "It's 12.", True),
        ("午前9時", "開始は午前9時です。", True),
    ],
)
def test_whether_an_answer_has_the_fact(fact: str, answer: str, right: bool) -> None:
    assert own.agrees(fact, answer) is right


class Says:
    def __init__(self, text: str) -> None:
        self.text = text

    def reply(self, *_: Any) -> Reply:
        return Reply(self.text)


PAGE = "Shifts start at 9:00 AM. Please wear closed-toe shoes and sign in first. " * 3


@pytest.mark.parametrize(
    ("written", "count"),
    [
        ("Question: When do shifts start?\nAnswer: 9:00 AM", 1),
        ("**Question:** When do shifts start?\n**Answer:** 9:00 AM", 1),
        ("Question: When do shifts start?\nAnswer: 8:00 AM", 0),
        ("Question: Do shifts start at 9:00 AM?\nAnswer: 9:00 AM", 0),
        ("Tell me about shifts\nAnswer: 9:00 AM", 0),
        ("I can't.", 0),
    ],
)
def test_only_questions_that_code_can_mark(written: str, count: int) -> None:
    found = own.suggest(Says(written), [("Shifts", PAGE)] * 3, organization="Shelf")
    assert len(found) == count


# --- Keeping the old one -------------------------------------------------------


def _settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


GEMINI = {"ai_provider": "gemini", "ai_api_key": "g"}


@pytest.mark.parametrize(
    ("before", "after", "key"),
    [
        ({}, GEMINI, ""),  # Ollama needs none
        (GEMINI, {**GEMINI, "ai_model": "other", "ai_api_key": "g2"}, "g2"),
        (GEMINI, {}, None),
        (GEMINI, {"backup_ai_provider": "gemini", "backup_ai_api_key": "b"}, "b"),
        (GEMINI, {"ai_provider": "openai", "ai_model": "x", "ai_api_key": "o"}, None),
    ],
)
def test_when_the_old_one_can_go_on(
    before: dict[str, Any], after: dict[str, Any], key: str | None
) -> None:
    saved = trial._without_key(first_choice(_settings(**before)), _settings(**before))
    assert "g" not in saved.values(), "a key is never saved"
    kept = trial._with_key(saved, _settings(**after))
    assert (kept.api_key if kept else None) == key


def test_ollama_may_move() -> None:
    """Into Docker, the same models have another address."""
    saved = trial._without_key(first_choice(_settings()), _settings())
    moved = _settings(ollama_url="http://host.docker.internal:11434", ai_model="new")
    kept = trial._with_key(saved, moved)
    assert kept and kept.base_url == "http://host.docker.internal:11434"
    assert trial._id(first_choice(_settings(ollama_url="http://x"))) == saved["id"]


def test_ollama_on_another_computer_is_found_again() -> None:
    there = _settings(ai_base_url="http://gpu:11434", ai_think="off")
    saved = trial._without_key(first_choice(there), there)
    kept = trial._with_key(saved, _settings(**GEMINI))
    assert kept and kept.base_url == "http://gpu:11434" and saved["think"] == "off"
