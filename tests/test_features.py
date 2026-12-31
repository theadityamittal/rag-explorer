"""Each feature, through the real application."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from slack_sdk.errors import SlackRequestError

from sherpa.models import PersonState
from tests.simulator.ai import call, replies, say
from tests.simulator.world import COORDINATOR

if TYPE_CHECKING:
    from tests.simulator.slack import Message
    from tests.simulator.world import World

LA_MONDAY_9 = datetime(2027, 1, 11, 17, 0, tzinfo=UTC)


def texts(messages: list[Message]) -> str:
    return "\n".join(m.text for m in messages)


# --- Setup ---------------------------------------------------------------------


def test_volunteers_who_join_before_setup_are_greeted_after_it(world: World) -> None:
    world.join("UANA", "Ana")
    assert not world.slack.seen_by("UANA")
    assert "still being set up" in world.ask("UANA", "Hello?").text

    world.set_up()
    # Ana wrote already and was promised word
    assert "welcome to" not in texts(world.slack.seen_by("UANA"))
    assert "Hi Ana, I'm ready now" in world.slack.seen_by("UANA")[-1].text

    world.slack.join("UBEN", "Ben")
    world.settle()
    assert "Hi Ben, welcome" in texts(world.slack.seen_by("UBEN"))


def test_joining_silently_before_setup(world: World) -> None:
    world.join("UBEN", "Ben")
    world.set_up()
    assert "Hi Ben, welcome" in texts(world.slack.seen_by("UBEN"))


def test_only_coordinators_can_open_the_controls(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    home = shelf.slack.open_home("UANA")
    assert "open_setup" not in str(home)

    # A press that didn't come from a button on their screen
    shelf.slack.homes["UANA"] = shelf.slack.open_home(COORDINATOR)
    views = len(shelf.slack.views)
    for button in ("open_setup", "show_progress", "read_website"):
        shelf.slack.press("UANA", button)
    shelf.settle()
    assert len(shelf.slack.views) == views


def test_an_admin_gets_a_setup_button_in_messages(world: World) -> None:
    message = world.ask(COORDINATOR, "hi")
    world.slack.press(COORDINATOR, "open_setup", message=message)
    assert world.slack.last_view(COORDINATOR)["callback_id"] == "setup"


def test_a_bad_address_is_refused_in_the_form(world: World) -> None:
    world.slack.open_home(COORDINATOR)
    world.slack.press(COORDINATOR, "open_setup")
    view = world.slack.last_view(COORDINATOR)
    answer = world.slack.submit(
        COORDINATOR, view, {"website": "riverside.org", "organization": "R"}
    )
    assert answer and answer["response_action"] == "errors"
    world.settle()
    assert not world.sherpa.store.setup().done


def test_setup_works_with_only_the_required_fields(world: World) -> None:
    world.slack.open_home(COORDINATOR)
    world.slack.press(COORDINATOR, "open_setup")
    view = world.slack.last_view(COORDINATOR)
    world.slack.submit(COORDINATOR, view, {"organization": "Tiny Org"})
    world.settle()
    world.join("UANA", "Ana")
    assert "plan is ready" in world.ask("UANA", "I'm a tutor").text
    tools = {t["function"]["name"] for t in world.ai.requests[-1]["tools"]}
    assert not tools & {"join_channel", "book_orientation", "draft_introduction"}


# --- What Sherpa knows ---------------------------------------------------------


def test_unknown_things_are_not_answered(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    answer = shelf.ask("UANA", "Is there a swimming pool?")
    assert "I don't know" in answer.text
    assert "From:" not in answer.text


def test_a_new_website_replaces_the_old_one(shelf: World) -> None:
    from tests.simulator.website import WebsiteSimulator, page

    other = WebsiteSimulator({"/": page("Tool Library", "Borrow a drill for a week.")})
    shelf.slack.open_home(COORDINATOR)
    shelf.slack.press(COORDINATOR, "open_setup")
    view = shelf.slack.last_view(COORDINATOR)
    shelf.slack.submit(COORDINATOR, view, {"website": other.url})
    shelf.settle()
    other.close()
    assert not shelf.sherpa.store.search("parking")
    assert shelf.sherpa.store.search("drill")


def test_a_website_that_breaks_keeps_its_old_pages(shelf: World) -> None:
    before = len(shelf.sherpa.store.sources())
    for path in ("/greeters", "/policies", "/visit"):
        shelf.website.pages[path] = 500
    shelf.pass_time(days=7)
    assert len(shelf.sherpa.store.sources()) == before
    assert "only 1 of 4 pages answered" in texts(shelf.slack.seen_by(COORDINATOR))


@pytest.mark.parametrize(
    ("home", "why"),
    [
        (500, "error 500"),
        (404, "error 404"),
        ("<html><body></body></html>", "no text I can read"),
        (("image/png", b"x"), "it's not a web page"),
    ],
)
def test_a_website_that_cannot_be_read(world: World, home: object, why: str) -> None:
    world.website.pages.clear()
    world.website.pages["/"] = home
    world.set_up()
    assert why in texts(world.slack.seen_by(COORDINATOR))


def test_an_unreachable_website(world: World) -> None:
    world.set_up(website="http://127.0.0.1:9")
    assert "couldn't reach it" in texts(world.slack.seen_by(COORDINATOR))


def test_a_coordinator_adds_and_removes_a_handbook(
    shelf: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.simulator.website import pdf

    book = pdf("Cover page", "Badges are in the drawer by the green door.")
    monkeypatch.setattr(shelf.sherpa.services.slack, "download", lambda *_, **__: book)
    file = {
        "id": "F1",
        "name": "Handbook.pdf",
        "filetype": "pdf",
        "url_private": "https://files.slack.com/F1",
    }
    # A volunteer's file is not read
    shelf.onboard("UANA", "Ana")
    shelf.slack.say("UANA", "", files=[file])
    shelf.settle()
    assert "can't open files" in shelf.slack.seen_by("UANA")[-1].text
    assert not shelf.sherpa.store.search("badges")

    shelf.slack.say(COORDINATOR, "", files=[file, {**file, "filetype": "docx"}])
    shelf.settle()
    said = texts(shelf.slack.seen_by(COORDINATOR))
    assert "I've read Handbook.pdf (2 pages)" in said
    assert "I left out" in said
    answer = shelf.ask("UANA", "Where are the badges?")
    assert "green door" in answer.text
    assert "From: Handbook, page 2" in answer.text

    shelf.slack.open_home(COORDINATOR)
    shelf.slack.press(COORDINATOR, "remove_source")
    assert not shelf.sherpa.store.search("badges")


# --- Asking a person -----------------------------------------------------------


def _ask_a_person(world: World) -> Message:
    world.onboard("UANA", "Ana")
    world.ask("UANA", "ask a person: Can I bring my dog?")
    request = world.slack.seen_by(COORDINATOR)[-1]
    assert "can i bring my dog?" in request.text.lower()
    return request


def _answer(world: World, request: Message, words: str, *, share: bool) -> None:
    world.slack.press(COORDINATOR, "answer_question", message=request)
    form = world.slack.last_view(COORDINATOR)
    chosen = [{"value": "share"}] if share else []
    world.slack.submit(COORDINATOR, form, {"answer": words, "share": chosen})
    world.settle()


def test_an_answer_saved_for_everyone_is_used_again(shelf: World) -> None:
    request = _ask_a_person(shelf)
    _answer(shelf, request, "Dogs are welcome in the garden.", share=True)
    assert "Dogs are welcome" in shelf.slack.seen_by("UANA")[-1].text

    shelf.onboard("UBEN", "Ben")
    answer = shelf.ask("UBEN", "Can I bring my dog?")
    assert "welcome in the garden" in answer.text
    assert "an answer from a coordinator" in answer.text
    assert "Ana" not in answer.text and "UANA" not in answer.text


def test_a_saved_question_leaves_personal_details_out(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "ask a person: I'm Ana and my knee is bad, can I sit on shifts?")
    request = shelf.slack.seen_by(COORDINATOR)[-1]
    shelf.slack.press(COORDINATOR, "answer_question", message=request)
    form = shelf.slack.last_view(COORDINATOR)
    shelf.slack.submit(
        COORDINATOR,
        form,
        {
            "answer": "Yes, there are stools by the front desk.",
            "share": [{"value": "share"}],
            "question": "Can I sit during a shift?",
        },
    )
    shelf.settle()
    shelf.onboard("UBEN", "Ben")
    shelf.ask("UBEN", "Can I sit on a shift?")
    seen_for_ben = str(shelf.ai.requests[-1]["messages"])
    assert "stools" in seen_for_ben
    assert "knee" not in seen_for_ben and "I'm Ana" not in seen_for_ben


def test_a_name_never_gets_into_a_saved_answer(shelf: World) -> None:
    request = _ask_a_person(shelf)
    shelf.slack.press(COORDINATOR, "answer_question", message=request)
    form = shelf.slack.last_view(COORDINATOR)
    values = {
        "answer": "Yes. I'll call you tonight, Ana",
        "share": [{"value": "share"}],
        "question": "Can I bring a dog?",
    }
    refused = shelf.slack.submit(COORDINATOR, form, values)
    assert refused and "Ana's name" in refused["errors"]["saved_answer"]
    shelf.slack.submit(COORDINATOR, form, {**values, "saved_answer": "Dogs are fine."})
    shelf.settle()
    assert "call you tonight" in shelf.slack.seen_by("UANA")[-1].text
    shelf.onboard("UBEN", "Ben")
    assert "Dogs are fine." in shelf.ask("UBEN", "Can I bring my dog?").text
    assert "tonight" not in str(shelf.ai.requests[-1]["messages"])


@pytest.mark.parametrize(
    ("words", "is_named"),
    [
        ("ana asked about dogs", True),
        ("Tell Ms Garcia it's fine", True),
        ("Bananas are welcome", False),
        ("Will volunteers need boots?", False),
        ("You may bring what you will.", False),
        ("Ask Will about boots", True),
    ],
)
def test_names_are_told_from_words(words: str, is_named: bool) -> None:
    from sherpa.personal import has_name

    assert has_name("Ana Garcia Will", words) == is_named


def test_an_answer_stays_private_unless_shared(shelf: World) -> None:
    request = _ask_a_person(shelf)
    _answer(shelf, request, "For you, yes.", share=False)
    assert "For you, yes." in shelf.slack.seen_by("UANA")[-1].text
    shelf.onboard("UBEN", "Ben")
    assert "I don't know" in shelf.ask("UBEN", "Can I bring my dog?").text


def test_the_first_of_two_answers_wins(shelf: World) -> None:
    shelf.slack.add_user("UEVE", "Eve", admin=True)
    request = _ask_a_person(shelf)
    shelf.slack.press(COORDINATOR, "answer_question", message=request)
    first = shelf.slack.last_view(COORDINATOR)
    shelf.slack.press("UEVE", "answer_question", message=request)
    second = shelf.slack.last_view("UEVE")
    before = len(shelf.slack.seen_by("UANA"))
    shelf.slack.submit(COORDINATOR, first, {"answer": "Yes"})
    shelf.slack.submit("UEVE", second, {"answer": "No"})
    shelf.settle()
    assert len(shelf.slack.seen_by("UANA")) == before + 1
    assert "Yes" in shelf.slack.seen_by("UANA")[-1].text
    assert "answered that already" in shelf.slack.seen_by("UEVE")[-1].text


def test_a_question_nobody_answers_is_chased_once(shelf: World) -> None:
    _ask_a_person(shelf)
    asked = len(shelf.slack.seen_by(COORDINATOR))
    shelf.pass_time(days=1)
    assert len(shelf.slack.seen_by(COORDINATOR)) == asked
    shelf.pass_time(days=1)
    assert "still open" in shelf.slack.seen_by(COORDINATOR)[-1].text
    assert "still waiting for an answer" in texts(shelf.slack.seen_by("UANA"))
    shelf.pass_time(hours=1)
    assert len(shelf.slack.seen_by(COORDINATOR)) == asked + 1


# --- Check-ins, reminders, the weekly summary ----------------------------------


def test_two_check_ins_and_then_silence(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")  # Tuesday, 10 AM
    before = len(shelf.slack.seen_by("UANA"))

    shelf.pass_time(days=2)
    assert len(shelf.slack.seen_by("UANA")) == before
    shelf.pass_time(days=1, hours=8)  # Friday, 6 PM: too late in the day
    assert len(shelf.slack.seen_by("UANA")) == before
    shelf.pass_time(hours=18)  # Saturday
    assert len(shelf.slack.seen_by("UANA")) == before
    shelf.pass_time(days=2)  # Monday noon
    assert "how is it going?" in shelf.slack.seen_by("UANA")[-1].text
    assert "What the organization does" in shelf.slack.seen_by("UANA")[-1].text
    shelf.pass_time(hours=1)
    assert len(shelf.slack.seen_by("UANA")) == before + 1

    shelf.pass_time(days=3)
    assert len(shelf.slack.seen_by("UANA")) == before + 2
    assert "I won't keep asking" in shelf.slack.seen_by("UANA")[-1].text
    for _ in range(4):
        shelf.pass_time(days=3)
    assert len(shelf.slack.seen_by("UANA")) == before + 2


def test_writing_back_starts_the_count_again(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.pass_time(days=3)
    message = shelf.slack.seen_by("UANA")[-1]
    shelf.slack.press("UANA", "check_in_continue", message=message, repeat=True)
    shelf.settle()
    done = shelf.sherpa.store.steps("UANA")
    assert [s.state.value for s in done][:2] == ["done", "in_progress"]
    person = shelf.sherpa.store.person("UANA")
    assert person and person.check_ins == 0


def test_check_ins_can_be_turned_off(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.pass_time(days=3)
    shelf.slack.press("UANA", "check_in_stop", message=shelf.slack.seen_by("UANA")[-1])
    count = len(shelf.slack.seen_by("UANA"))
    shelf.pass_time(days=5)
    assert len(shelf.slack.seen_by("UANA")) == count


def test_no_check_in_for_someone_who_left(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    count = len(shelf.slack.seen_by("UANA"))
    shelf.slack.users["UANA"]["deleted"] = True
    shelf.pass_time(days=3)
    assert len(shelf.slack.seen_by("UANA")) == count


def test_the_weekly_summary(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.onboard("UBEN", "Ben")
    for _ in range(6):
        shelf.ask("UBEN", "What's next")
    shelf.clock.moment = LA_MONDAY_9
    shelf.pass_time(minutes=1)
    summaries = [
        m for m in shelf.slack.seen_by(COORDINATOR) if "Onboarding this week" in m.text
    ]
    assert len(summaries) == 1
    text = summaries[0].text
    assert "Joined: 2" in text
    assert "Finished: 1 (<@UBEN>)" in text
    assert "<@UANA>, 0 of 6 steps, on “What the organization does”" in text
    assert "no orientation booked · *gone quiet*" in text

    shelf.pass_time(hours=2)
    shelf.pass_time(days=1)
    again = [
        m for m in shelf.slack.seen_by(COORDINATOR) if "Onboarding this week" in m.text
    ]
    assert len(again) == 1


def test_a_reminder_arrives_once_at_its_time(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "remind me at 2027-01-05T15:00 to bring my form")
    count = len(shelf.slack.seen_by("UANA"))
    shelf.pass_time(hours=4)
    assert len(shelf.slack.seen_by("UANA")) == count
    shelf.pass_time(hours=1)
    shelf.pass_time(minutes=1)
    assert len(shelf.slack.seen_by("UANA")) == count + 1
    assert "bring my form" in shelf.slack.seen_by("UANA")[-1].text


def test_a_late_reminder_still_arrives_and_says_so(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "remind me at 2027-01-05T15:00 to bring my form")
    shelf.sherpa.stop()  # the computer was off from three until the next morning
    shelf.clock.forward(hours=22)
    shelf.sherpa = shelf.build()
    shelf.sherpa.start()
    shelf.pass_time(minutes=1)
    late = shelf.slack.seen_by("UANA")[-1].text
    assert "This reminder is late, sorry" in late
    assert "January 5 at 3:00 PM" in late and "bring my form" in late


def test_a_reminder_the_day_before_orientation(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.onboard("UBEN", "Ben")
    shelf.ask("UANA", "Book me for orientation")
    shelf.ask("UBEN", "Book me for orientation")
    slot = shelf.booking("UANA")
    assert slot
    shelf.clock.moment = slot.starts_at - timedelta(hours=23)
    shelf.ask("UBEN", "Cancel my booking")
    shelf.pass_time(minutes=1)
    shelf.pass_time(hours=1)
    told = [m for m in shelf.slack.seen_by("UANA") if "is coming up" in m.text]
    assert len(told) == 1 and "210 Mill Street" in told[0].text
    assert "is coming up" not in texts(shelf.slack.seen_by("UBEN"))

    # Booking in the last hours needs no reminder
    shelf.ask("UBEN", "Book me for orientation")
    shelf.pass_time(hours=1)
    assert "is coming up" not in texts(shelf.slack.seen_by("UBEN"))


def test_once_orientation_has_passed(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.onboard("UBEN", "Ben")
    shelf.ask("UANA", "Book me for orientation")
    shelf.clock.moment = datetime(2027, 1, 18, 17, 1, tzinfo=UTC)  # a Monday, all over
    shelf.pass_time(minutes=1)
    summary = shelf.slack.seen_by(COORDINATOR)[-1].text
    assert "*No orientation places left*, and 1 still need one" in summary

    shelf.ask("UANA", "hi")
    request = shelf.ai.requests[-1]
    assert "They were booked for" in request["messages"][0]["content"]
    assert "cancel_orientation" not in str(request["tools"])
    shelf.ask("UBEN", "hi")
    assert "No times are on offer" in shelf.ai.requests[-1]["messages"][0]["content"]


def test_a_reminder_can_be_cancelled(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    tools = {t["function"]["name"] for t in shelf.ai.requests[-1]["tools"]}
    assert "cancel_reminder" not in tools  # nothing to cancel yet
    shelf.ask("UANA", "remind me at 2027-01-05T15:00 to bring my form")
    shelf.ask("UANA", "hi")
    assert "bring my form" in shelf.ai.requests[-1]["messages"][0]["content"]
    shelf.ask("UANA", "forget the reminder")
    count = len(shelf.slack.seen_by("UANA"))
    shelf.pass_time(hours=6)
    assert len(shelf.slack.seen_by("UANA")) == count


def test_a_reminder_in_the_past_is_refused(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    answer = shelf.ask("UANA", "remind me at 2026-01-05T15:00 to bring my form")
    assert "That time has passed" in answer.text


# --- Introductions -------------------------------------------------------------


def test_an_introduction_needs_a_press_and_posts_once(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.slack.say("UANA", "Please introduce me")
    shelf.settle()
    draft = next(
        m for m in shelf.slack.seen_by("UANA") if "post_introduction" in str(m.blocks)
    )
    assert not shelf.slack.in_channel("CGREET")

    shelf.slack.press("UANA", "post_introduction", message=draft, repeat=True)
    shelf.settle()
    shelf.slack.press("UANA", "post_introduction", message=draft)
    shelf.settle()
    posts = shelf.slack.in_channel("CGREET")
    assert len(posts) == 1
    assert "Hi, I'm new here!" in posts[0].text


def test_someone_else_cannot_post_it(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.slack.say("UANA", "Please introduce me")
    shelf.settle()
    draft = next(
        m for m in shelf.slack.seen_by("UANA") if "post_introduction" in str(m.blocks)
    )
    shelf.onboard("UBEN", "Ben")
    shelf.slack.press("UBEN", "post_introduction", message=draft)
    shelf.settle()
    assert not shelf.slack.in_channel("CGREET")


# --- Orientation ---------------------------------------------------------------


def test_only_as_many_as_there_are_places(shelf: World) -> None:
    for user, name in (("UANA", "Ana"), ("UBEN", "Ben"), ("UCAT", "Cat")):
        shelf.onboard(user, name)
    for user in ("UANA", "UBEN", "UCAT"):
        shelf.slack.say(user, "Book me for orientation")
    shelf.settle()
    slots = shelf.sherpa.store.slots()
    assert [s.booked for s in slots] in ([2, 1], [2, 0])
    assert all(s.booked <= s.capacity for s in slots)


def test_a_changed_time_reaches_who_is_booked(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Book me for orientation")
    slot = shelf.booking("UANA")
    assert slot
    shelf.slack.open_home(COORDINATOR)
    shelf.slack.press(COORDINATOR, "open_setup")
    view = shelf.slack.last_view(COORDINATOR)
    assert "(1 booked)" in str(view)
    later = int(slot.starts_at.timestamp()) + 3600
    shelf.pass_time(minutes=2)
    shelf.slack.submit(COORDINATOR, view, {f"slot_{slot.id}": later})
    shelf.settle()
    assert "Your orientation has changed" in texts(shelf.slack.seen_by("UANA"))
    files = [u["content"] for u in shelf.slack.uploads.values()]
    assert len(files) == 2
    uids = {line for f in files for line in f.splitlines() if line.startswith("UID")}
    numbers = [
        int(line.split(":")[1])
        for f in files
        for line in f.splitlines()
        if line.startswith("SEQUENCE")
    ]
    assert len(uids) == 1 and numbers[1] > numbers[0]


def test_a_withdrawn_time_frees_and_tells_who_was_booked(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Book me for orientation")
    slot = shelf.booking("UANA")
    assert slot
    shelf.slack.open_home(COORDINATOR)
    shelf.slack.press(COORDINATOR, "open_setup")
    view = shelf.slack.last_view(COORDINATOR)
    shelf.slack.submit(COORDINATOR, view, {f"slot_{slot.id}": None})
    shelf.settle()
    assert shelf.booking("UANA") is None
    assert "has been cancelled" in shelf.slack.seen_by("UANA")[-1].text


# --- Privacy -------------------------------------------------------------------


def test_only_coordinators_hear_about_others(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    assert "can't share" in shelf.ask("UANA", "who's stuck?").text
    names = {t["function"]["name"] for t in shelf.ai.requests[-1]["tools"]}
    assert "team_progress" not in names
    assert "gone quiet out of 1" in shelf.ask(COORDINATOR, "who's stuck?").text

    # The moment the role goes, so does the tool
    shelf.slack.add_user("UEVE", "Eve", admin=True)
    assert "gone quiet" in shelf.ask("UEVE", "who's stuck?").text
    shelf.slack.users["UEVE"]["is_admin"] = False
    assert "can't share" in shelf.ask("UEVE", "who's stuck?").text


def test_coordinators_cannot_book_themselves_by_accident(shelf: World) -> None:
    shelf.ask(COORDINATOR, "Move Ana to Tuesday")
    offered = {t["function"]["name"] for t in shelf.ai.requests[-1]["tools"]}
    assert "team_progress" in offered
    assert not offered & {"book_orientation", "draft_introduction"}


def test_a_channel_gets_the_handbook_and_nothing_personal(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.slack.say("UANA", "<@USHERPA> where can I park?", channel="CGREET")
    shelf.settle()
    request = shelf.ai.requests[-1]
    assert [t["function"]["name"] for t in request["tools"]] == ["search_handbook"]
    sent = str(request["messages"])
    assert "Ana" not in sent and "Their plan" not in sent
    reply = shelf.slack.in_channel("CGREET")[-1]
    assert "library's lot" in reply.text and reply.thread_ts


def test_deleting_my_data_leaves_nothing_behind(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Book me for orientation")
    shelf.ask("UANA", "ask a person: Is my zebra allergy a problem?")
    shelf.ask("UANA", "remind me at 2027-02-05T15:00 to feed the zebra")
    shelf.slack.open_home("UANA")
    shelf.slack.press("UANA", "delete_my_data")
    shelf.settle()

    assert "I've deleted what I held" in shelf.slack.seen_by("UANA")[-1].text
    assert all(s.booked == 0 for s in shelf.sherpa.store.slots())
    store = shelf.sherpa.store
    assert store.person("UANA").state == PersonState.EXISTING  # type: ignore[union-attr]
    db = sqlite3.connect(shelf.settings.database_path)
    dump = "\n".join(db.iterdump()).lower()
    assert "zebra" not in dump and "'ana'" not in dump

    # And they aren't greeted again, but can come back
    count = len(shelf.slack.seen_by("UANA"))
    shelf.restart()
    assert len(shelf.slack.seen_by("UANA")) == count
    assert "plan is ready" in shelf.ask("UANA", "I'm a greeter").text


def test_starting_over(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Book me for orientation")
    message = shelf.ask("UANA", "Start over")
    shelf.slack.press("UANA", "start_over", message=message)
    shelf.settle()
    assert not shelf.sherpa.store.steps("UANA")
    assert shelf.booking("UANA") is None
    assert "plan is ready" in shelf.ask("UANA", "I'm a driver").text
    person = shelf.sherpa.store.person("UANA")
    assert person and person.role == "driver"


# --- Other ---------------------------------------------------------------------


def test_the_plan_can_change_but_not_what_is_done(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "What's next")
    shelf.ask("UANA", "Something else instead, please")
    steps = shelf.sherpa.store.steps("UANA")
    assert [s.title for s in steps] == [
        "What the organization does",
        "What a greeter does",
        "New step",
        "Wrap-up",
    ]
    assert [s.state.value for s in steps][:2] == ["done", "in_progress"]


def _states(world: World) -> dict[str, str]:
    return {s.about.value: s.state.value for s in world.sherpa.store.steps("UANA")}


def test_steps_follow_what_really_happened(shelf: World) -> None:
    """Being added to a channel or booked ticks that step, and cancelling unticks it."""
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Add me to the greeters channel")
    assert _states(shelf)["channel"] == "done"
    shelf.ask("UANA", "Book me for orientation")
    assert _states(shelf)["orientation"] == "done"
    for _ in range(4):
        shelf.ask("UANA", "What's next")
    person = shelf.sherpa.store.person("UANA")
    assert person and person.state == PersonState.FINISHED

    shelf.ask("UANA", "Cancel my booking")
    person = shelf.sherpa.store.person("UANA")
    assert person and person.state == PersonState.ONBOARDING and not person.finished_at
    assert _states(shelf)["orientation"] == "in_progress"


def test_a_withdrawn_time_reopens_its_step(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Book me for orientation")
    slot = shelf.booking("UANA")
    assert slot
    shelf.slack.open_home(COORDINATOR)
    shelf.slack.press(COORDINATOR, "open_setup")
    view = shelf.slack.last_view(COORDINATOR)
    shelf.slack.submit(COORDINATOR, view, {f"slot_{slot.id}": None})
    shelf.settle()
    assert not shelf.booking("UANA")
    assert _states(shelf)["orientation"] == "pending"


def test_a_booking_stands_when_the_file_cannot_be_sent(
    shelf: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(**_: object) -> None:
        raise SlackRequestError("no uploads")

    shelf.onboard("UANA", "Ana")
    monkeypatch.setattr(shelf.sherpa.services.slack, "send_file", refuse)
    shelf.ask("UANA", "Book me for orientation")
    assert shelf.booking("UANA") and _states(shelf)["orientation"] == "done"
    assert "couldn't be sent" in shelf.ai.requests[-1]["messages"][-1]["content"]


def test_old_conversations_are_forgotten(shelf: World) -> None:
    request = _ask_a_person(shelf)
    _answer(shelf, request, "Yes.", share=False)
    shelf.pass_time(days=91)
    store = shelf.sherpa.store
    assert "dog" not in str(store.recent_messages("UANA"))
    assert store.question(1) is None
    assert store.person("UANA")


# --- Languages -----------------------------------------------------------------


def test_fixed_messages_come_in_the_persons_language(shelf: World) -> None:
    shelf.slack.join("UANA", "Ana", locale="es-MX")
    shelf.settle()
    assert shelf.slack.seen_by("UANA")[-1].text.startswith("(Spanish) Hi Ana")


def test_a_failed_translation_falls_back_to_english(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.sherpa.store.update_person("UANA", language="Portuguese")
    shelf.ai.fail("500", "500", "500", "500")
    shelf.pass_time(days=3)
    assert "how is it going?" in shelf.slack.seen_by("UANA")[-1].text


def test_ratings_are_counted(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    answer = shelf.ask("UANA", "Where can I park?")
    options = answer.blocks[-1]["elements"][0]
    options["value"] = options["negative_button"]["value"]
    shelf.slack.press("UANA", "rate_answer", message=answer, repeat=True)
    assert shelf.sherpa.store.feedback_since(datetime(2020, 1, 1, tzinfo=UTC)) == (0, 1)


def test_the_daily_limit(shelf: World) -> None:
    shelf.sherpa.services.settings.messages_per_person_per_day = 2
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Where can I park?")
    asked = len(shelf.ai.requests)
    assert "write again tomorrow" in shelf.ask("UANA", "And now?").text
    assert len(shelf.ai.requests) == asked
    shelf.pass_time(days=1, minutes=1)
    assert "write again" not in shelf.ask("UANA", "Where can I park?").text


def test_a_direct_message_is_one_conversation(shelf: World) -> None:
    """Answers come right below, unless someone writes in a thread themselves."""
    shelf.onboard("UANA", "Ana")
    slack = shelf.slack
    assert not shelf.ask("UANA", "Where can I park?").thread_ts
    shelf.ask("UANA", "Book me for orientation")  # sends a calendar file as well
    shelf.ask("UANA", "Introduce me to the greeters")  # and a draft
    assert not any(m.thread_ts for m in slack.seen_by("UANA"))
    assert not slack.statuses  # setting one makes Slack open a thread

    root = slack.seen_by("UANA")[0].ts
    assert shelf.ask("UANA", "Where can I park?", thread_ts=root).thread_ts == root
    slack.say("UANA", "<@USHERPA> where can I park?", channel="CGREET")
    asked = slack.messages[-1].ts
    shelf.settle()
    assert slack.in_channel("CGREET")[-1].thread_ts == asked


def test_carrying_on_after_a_check_in_stays_in_the_conversation(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    for _ in range(14):
        shelf.pass_time(hours=12)
    nudge = next(m for m in shelf.slack.seen_by("UANA") if "check_in" in str(m.blocks))
    shelf.slack.press("UANA", "check_in_continue", message=nudge)
    shelf.settle()
    assert not shelf.slack.seen_by("UANA")[-1].thread_ts


# --- Memory --------------------------------------------------------------------


def test_a_thread_in_a_channel_goes_on(shelf: World) -> None:
    """It knows what was asked there before, by anyone, and nothing from elsewhere."""
    shelf.onboard("UANA", "Ana")
    shelf.join("UBEN", "Ben")
    shelf.ask("UANA", "My zebra is called Zoe")
    first = shelf.slack.say("UANA", "<@USHERPA> where can I park?", channel="CGREET")
    shelf.settle()

    def goes_on(user: str, channel: str, thread_ts: str) -> list[dict[str, Any]]:
        text = "<@USHERPA> and on Sundays?"
        shelf.slack.say(user, text, channel=channel, thread_ts=thread_ts)
        shelf.settle()
        asked = [
            r["messages"]
            for r in shelf.ai.requests
            if "and on Sundays?" in r["messages"][-1]["content"]
            and "You are Sherpa" in r["messages"][0]["content"]
        ]
        return asked[-1][1:]

    messages = goes_on("UBEN", "CGREET", first.ts)
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "where can I park?" in messages[0]["content"]
    assert "library's lot" in messages[1]["content"]
    assert "zebra" not in str(messages)
    assert len(goes_on("UBEN", "CWARE", first.ts)) == 1  # another channel
    assert len(goes_on("UANA", "CGREET", "")) == 1  # a new thread
    assert "zebra" not in str(goes_on("UANA", "CGREET", first.ts))
    assert "park" not in str(shelf.sherpa.store.recent_messages("UBEN"))


def test_looking_back_reads_only_your_own_conversation_in_slack(shelf: World) -> None:
    """Nothing older than what the model is shown is kept, except by Slack."""
    store = shelf.sherpa.store
    shelf.onboard("UANA", "Ana")
    shelf.onboard("UBEN", "Ben")
    shelf.ask("UBEN", "My lion likes the parking lot")
    shelf.ask("UANA", "My zebra likes the parking lot")
    assert not store.has_older_messages("UANA")  # all of it is shown anyway
    for i in range(12):
        shelf.clock.forward(minutes=1)
        shelf.ask("UANA", f"thanks {i}")
    assert store.has_older_messages("UANA")
    assert "zebra" not in str([dict(r) for r in store._all("SELECT * FROM messages")])

    def look_back(words: str) -> str:
        shelf.ai.brain = replies(call(("look_back", {"query": words})), say("There."))
        shelf.ask("UANA", "What did I say back then?")
        (action,) = store.actions(store.recent_jobs(1)[0]["id"])
        assert action.result and [*action.result] == ["found"], "nothing is kept"
        found = [m for m in shelf.ai.requests[-1]["messages"] if m["role"] == "tool"]
        return str(json.loads(found[-1]["content"])["messages"])

    assert "My zebra likes" in look_back("zebras park")
    assert "lion" not in look_back("lion parking")
    assert look_back('the "*') == "[]"

    # What they had forgotten isn't read again, though Slack still has it
    shelf.slack.open_home("UANA")
    shelf.clock.forward(minutes=1)
    shelf.slack.press("UANA", "forget_conversation")
    shelf.settle()
    assert store.steps("UANA"), "the plan stays"
    assert "zebra" not in str([dict(r) for r in store._all("SELECT * FROM inbox")])
    for i in range(12):
        shelf.clock.forward(minutes=1)
        shelf.ai.brain = replies(say("Fine."))
        shelf.ask("UANA", f"thanks {i}")
    assert "zebra" not in look_back("zebras park")


def test_a_person_sees_and_deletes_what_is_remembered(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    store = shelf.sherpa.store
    store.update_person("UANA", facts=["Has a van", "Speaks <Dutch> & French"])
    home = str(shelf.slack.open_home("UANA"))
    assert "What I remember about you" in home and "&lt;Dutch&gt;" in home
    shelf.slack.press("UANA", "forget_fact")
    shelf.settle()
    person = store.person("UANA")
    assert person and person.facts == ("Speaks <Dutch> & French",)
    assert "Has a van" not in str(shelf.slack.homes["UANA"])


def test_the_model_can_look_back(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")

    def offered() -> set[str]:
        return {t["function"]["name"] for t in shelf.ai.requests[-2].get("tools", [])}

    shelf.ask("UANA", "My zebra is called Zoe")
    for i in range(12):
        shelf.clock.forward(minutes=1)
        shelf.ask("UANA", f"thanks {i}")
    shelf.ai.brain = replies(
        call(("look_back", {"query": "zebra name"})), say("It's called Zoe.")
    )
    assert "Zoe" in shelf.ask("UANA", "What did I call my zebra?").text
    job = shelf.sherpa.store.recent_jobs(1)[0]["id"]
    (action,) = shelf.sherpa.store.actions(job)
    assert action.result and action.result["found"]
    shelf.slack.say("UANA", "<@USHERPA> hello", channel="CGREET")
    shelf.settle()
    assert "look_back" not in offered()
