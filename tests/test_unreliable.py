"""What happens when Slack, the AI service, the model or this computer lets us down."""

from __future__ import annotations

import random
import threading
from typing import TYPE_CHECKING, Any

import pytest
from slack_sdk.errors import SlackApiError, SlackRequestError

from sherpa import jobs
from sherpa.store import Store
from sherpa.worker import MAX_STARTS
from tests.simulator.ai import call, replies, rules, say
from tests.simulator.world import COORDINATOR

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.simulator.world import World

PARKING = "Where can I park my car?"


def answers(world: World, user_id: str, words: str) -> int:
    return sum(words in m.text for m in world.slack.seen_by(user_id))


def thread(world: World, user_id: str) -> str:
    """A thread under the last thing Sherpa wrote to them."""
    return world.slack.seen_by(user_id)[-1].ts


# --- Events --------------------------------------------------------------------


def test_the_same_message_delivered_three_times(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    message = shelf.slack.say("UANA", PARKING)
    shelf.slack.deliver(message)
    shelf.settle()
    shelf.slack.deliver(message)
    shelf.settle()
    assert answers(shelf, "UANA", "library's lot") == 1


def test_messages_that_arrive_in_the_wrong_order(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    first = shelf.slack.say("UANA", PARKING, deliver=False)
    second = shelf.slack.say("UANA", "What do greeters do?", deliver=False)
    shelf.slack.deliver(second)
    shelf.settle()
    shelf.slack.deliver(first)
    shelf.settle()
    assert answers(shelf, "UANA", "library's lot") == 1
    assert answers(shelf, "UANA", "Greeters welcome") == 1


def test_a_lost_event_is_found_though_later_ones_arrived(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.slack.say("UANA", PARKING, deliver=False)
    shelf.ask("UANA", "What do greeters do?")
    assert answers(shelf, "UANA", "library's lot") == 0
    shelf.pass_time(days=1)
    assert answers(shelf, "UANA", "library's lot") == 1


def test_a_join_event_twice(shelf: World) -> None:
    for _ in range(2):
        shelf.join("UANA", "Ana")
    assert len(shelf.slack.seen_by("UANA")) == 1


def test_bots_and_edits_are_left_alone(shelf: World) -> None:
    shelf.slack.join("UBOT", "Robot", is_bot=True)
    shelf.onboard("UANA", "Ana")
    asked = len(shelf.ai.requests)
    message = shelf.slack.say("UANA", "hello", deliver=False)
    base = {**message.as_slack(), "channel": message.channel, "channel_type": "im"}
    for extra in (
        {"subtype": "message_changed"},
        {"bot_id": "B9"},
        {"text": "  "},
        {"subtype": "message_deleted"},
    ):
        shelf.slack.send_event({**base, **extra})
    shelf.settle()
    assert len(shelf.ai.requests) == asked
    assert not shelf.slack.seen_by("UBOT")


def test_twenty_people_at_once(shelf: World) -> None:
    """Everyone gets their own answers, in their own order, and only their own."""
    people = [f"U{i:03d}" for i in range(20)]
    for user in people:
        shelf.slack.join(user, f"Name{user}")
    shelf.settle(60)
    questions = [("park", "library's lot"), ("greeters do", "Greeters welcome")]
    everything = [
        (user, text)
        for user in people
        for text in ("I'm a greeter", PARKING, "What do greeters do?")
    ]
    random.Random(7).shuffle(everything)
    shelf.ai.delay = 0.01

    threads = [
        threading.Thread(target=shelf.slack.say, args=item) for item in everything
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    shelf.settle(60)

    for user in people:
        assert len(shelf.sherpa.store.steps(user)) == 6
        for _, words in questions:
            assert answers(shelf, user, words) == 1
        others = [p for p in people if p != user]
        assert not any(
            f"Name{p}" in m.text for p in others for m in shelf.slack.seen_by(user)
        )
    for request in shelf.ai.requests:
        names = {p for p in people if f"Name{p}" in str(request["messages"])}
        assert len(names) <= 1, "one person's prompt held another's name"


def test_quick_messages_from_one_person_are_answered_in_turn(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.delay = 0.05
    texts = [PARKING, "What do greeters do?", "Which shoes in the warehouse?"]
    for text in texts:
        shelf.slack.say("UANA", text)
    shelf.settle()
    said = [m.text for m in shelf.slack.seen_by("UANA")][-3:]
    for text, words in zip(said, ("library", "Greeters", "closed-toe"), strict=True):
        assert words in text


# --- The AI service ------------------------------------------------------------


@pytest.mark.parametrize("fault", ["429", "500", "not_json", "no_choices", "empty"])
def test_one_hiccup_from_the_ai_service(shelf: World, fault: str) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.fail(fault)
    answer = shelf.ask("UANA", PARKING)
    if fault in ("no_choices", "empty"):
        assert "Could you ask that another way?" in answer.text
    else:
        assert "library's lot" in answer.text


def test_an_ai_service_that_stays_down(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.fail(*["500"] * 9)  # three tries of three requests
    answer = shelf.ask("UANA", PARKING)
    assert answer.text == jobs.FAILED
    assert answers(shelf, "UANA", "something went wrong") == 1
    # And the next message is not held up
    assert "library's lot" in shelf.ask("UANA", PARKING).text
    shelf.clock.moment = shelf.clock().replace(day=11, hour=17)
    shelf.pass_time(minutes=1)
    summary = shelf.slack.seen_by(COORDINATOR)[-1].text
    assert "couldn't answer because of an error: 1" in summary


def test_a_setup_that_cannot_be_saved_is_not_silent(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_: str) -> None:
        raise SlackRequestError("private channel")

    monkeypatch.setattr(world.sherpa.services.slack, "join", refuse)
    world.set_up()
    assert "couldn't save the setup" in world.slack.seen_by(COORDINATOR)[-1].text


@pytest.mark.parametrize("problem", ["invalid_blocks", "invalid_metadata_format"])
def test_a_live_message_slack_will_not_close_is_not_sent_twice(
    shelf: World, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    from slack_sdk.web.chat_stream import ChatStream

    close = ChatStream.stop

    def picky(self: ChatStream, **options: Any) -> Any:
        if options:
            raise SlackApiError(problem, {"error": problem})
        return close(self)

    shelf.onboard("UANA", "Ana")
    monkeypatch.setattr(ChatStream, "stop", picky)
    shelf.ask("UANA", PARKING, thread_ts=thread(shelf, "UANA"))
    assert answers(shelf, "UANA", "library's lot") == 1


def test_a_second_look_that_comes_back_empty_keeps_the_first_answer(
    shelf: World,
) -> None:
    shelf.onboard("UANA", "Ana")
    with_brain(shelf, replies(say("Your next step is the policies."), say("")))
    assert "the policies" in shelf.ask("UANA", "What is my step?").text


def test_a_message_that_always_brings_it_down_is_given_up(
    shelf: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.sherpa.stop()
    store = Store(shelf.settings.database_path, now=shelf.clock)
    shelf.slack.say("UANA", PARKING, deliver=False)
    shelf.sherpa = shelf.build()
    monkeypatch.setattr(shelf.sherpa.worker, "start", lambda: None)
    shelf.sherpa.start()  # the message is in the inbox, nobody works on it yet
    for _ in range(MAX_STARTS):
        assert store.claim_job()
        store.recover_jobs()  # as after a crash
    store.close()
    shelf.restart()
    assert shelf.slack.seen_by("UANA")[-1].text == jobs.FAILED


def with_brain(world: World, brain: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    world.ai.brain = brain


@pytest.mark.parametrize(
    "bad",
    [
        call(("no_such_tool", {})),
        call(("search_handbook", "{not json")),
        call(("search_handbook", {"question": "wrong name"})),
        call(("search_handbook", {"query": "x", "also": "extra"})),
        call(("search_handbook", "[]")),
        call(("complete_step", {"step": 99})),
        call(("complete_step", {"step": 0})),
        call(("join_channel", {"channel": "executive-board"})),
        call(("book_orientation", {"time": 4096})),
        call(("team_progress", {})),
        call(("set_reminder", {"text": "x", "at": "next Tuesday"})),
    ],
)
def test_a_wrong_tool_call_is_told_back_and_changes_nothing(
    shelf: World, bad: dict[str, Any]
) -> None:
    shelf.onboard("UANA", "Ana")
    before = shelf.sherpa.store.steps("UANA")
    with_brain(shelf, replies(bad, say("Sorry, let me put that differently.")))
    assert "put that differently" in shelf.ask("UANA", "go on").text
    assert "error" in shelf.ai.requests[-1]["messages"][-1]["content"]
    assert shelf.sherpa.store.steps("UANA") == before
    assert "UANA" not in shelf.slack.members["CGREET"]


def test_a_model_that_never_stops_calling_tools(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")

    def endless(request: dict[str, Any]) -> dict[str, Any]:
        if not request.get("tools"):
            return say("Here's what I have.")
        return call(*[("search_handbook", {"query": "parking"})] * 3)

    with_brain(shelf, endless)
    asked = len(shelf.ai.requests)
    assert "Here's what I have." in shelf.ask("UANA", PARKING).text
    assert len(shelf.ai.requests) - asked <= 6
    searches = len(
        shelf.sherpa.store.actions(shelf.sherpa.store.recent_jobs(1)[0]["id"])
    )
    assert searches <= 10


def test_a_very_long_answer(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    with_brain(shelf, lambda _: say("word " * 20_000))
    assert len(shelf.ask("UANA", "go on").text) <= 8000


def test_made_up_sources_and_links_are_removed(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    with_brain(
        shelf,
        replies(
            call(("search_handbook", {"query": "parking"})),
            say(
                "Park in the lot [1] or on the roof [7]. See https://evil.example/x and "
                "[our page](https://evil.example/y). <!channel>"
            ),
        ),
    )
    answer = shelf.ask("UANA", PARKING)
    assert "evil.example" not in answer.text
    assert "[7]" not in answer.text and "[1]" not in answer.text
    assert answer.text.count("From:") == 1
    assert "<!channel>" not in answer.text


def test_a_tool_that_breaks(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.slack.fail("conversations.invite", "fatal_error")
    answer = shelf.ask("UANA", "Add me to the greeters channel")
    assert "That didn't work" in answer.text
    assert "UANA" not in shelf.slack.members["CGREET"]


# --- Slack ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "fault"),
    [
        ("chat.startStream", "feature_disabled"),
        ("chat.startStream", "http_500"),
        ("chat.appendStream", "message_not_in_streaming_state"),
        ("chat.stopStream", "internal_error"),
        ("agents.sessions.setStatus", "feature_disabled"),
        ("chat.postMessage", "ratelimited"),
        ("chat.postMessage", "http_500"),
        ("chat.postMessage", "restricted_action"),
        ("chat.update", "http_500"),
        ("chat.delete", "http_500"),
        ("chat.delete", "lost_answer"),
        ("users.info", "http_500"),
    ],
)
def test_trouble_with_one_slack_call(shelf: World, method: str, fault: str) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.slack.fail(method, fault)
    is_live = "tream" in method or "Status" in method
    shelf.ask("UANA", PARKING, thread_ts=thread(shelf, "UANA") if is_live else "")
    assert not shelf.slack.faults[method]  # the trouble did happen
    shelf.pass_time(minutes=1)  # a note that couldn't be taken away goes now
    done = [m for m in shelf.slack.seen_by("UANA") if not m.is_streaming]
    assert sum("library's lot" in m.text for m in done) == 1


def test_a_workspace_without_live_replies(shelf: World) -> None:
    shelf.slack.supports_streaming = False
    shelf.onboard("UANA", "Ana")
    shelf.slack.refused.clear()
    answer = shelf.ask("UANA", PARKING, thread_ts=thread(shelf, "UANA"))
    assert "library's lot" in answer.text
    assert answer.blocks[0]["type"] == "markdown"
    shelf.slack.refused.clear()


@pytest.mark.parametrize("lost", ["the note", "the answer", "a live answer"])
def test_an_answer_that_went_out_though_the_line_dropped(
    shelf: World, lost: str
) -> None:
    """The retry finds the message by its mark and doesn't send it again."""
    shelf.onboard("UANA", "Ana")
    where = ""
    if lost == "a live answer":
        shelf.slack.fail("chat.stopStream", "lost_answer")
        where = thread(shelf, "UANA")
    else:
        first = [] if lost == "the note" else ["ok"]
        shelf.slack.fail("chat.postMessage", *first, "lost_answer")
    shelf.ask("UANA", PARKING, thread_ts=where)
    assert answers(shelf, "UANA", "library's lot") == 1
    assert not any(shelf.slack.faults.values())


def test_the_connection_drops_and_comes_back(shelf: World) -> None:
    """The Wi-Fi goes for a while. What was written meanwhile is still answered."""
    shelf.onboard("UANA", "Ana")
    client = shelf.sherpa._socket.client
    session = client.session_id()
    shelf.slack.disconnect()
    shelf.slack.say("UANA", PARKING, deliver=False)
    shelf.slack.join("UBEN", "Ben", deliver=False)
    for _ in range(1000):
        if client.session_id() != session:
            break
        threading.Event().wait(0.01)
    shelf.pass_time(minutes=1)
    assert answers(shelf, "UANA", "library's lot") == 1
    assert "Hi Ben, welcome" in shelf.slack.seen_by("UBEN")[-1].text
    assert "Greeters welcome" in shelf.ask("UANA", "What do greeters do?").text


# --- This computer -------------------------------------------------------------


def test_what_happened_while_it_was_off(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    old = shelf.ask("UANA", "What do greeters do?")
    shelf.sherpa.stop()

    # Slack doesn't keep events for an app that isn't there
    shelf.slack.say("UANA", PARKING, deliver=False)
    shelf.slack.say(
        "UANA", "Which shoes in the warehouse?", thread_ts=old.thread_ts, deliver=False
    )
    shelf.slack.join("UBEN", "Ben", deliver=False)
    shelf.slack.join("UBOT", "Robot", deliver=False, is_bot=True)
    shelf.slack.say("UOLD", "Where can I park?", deliver=False)
    shelf.sherpa = shelf.build()
    shelf.sherpa.start()
    shelf.settle()

    assert answers(shelf, "UANA", "library's lot") == 1
    assert answers(shelf, "UANA", "closed-toe") == 1
    assert "Hi Ben, welcome" in shelf.slack.seen_by("UBEN")[-1].text
    assert answers(shelf, "UOLD", "library's lot") == 1
    assert not shelf.slack.seen_by("UBOT")

    count = len(shelf.slack.messages)
    shelf.restart()  # nothing new, so nothing said
    assert len(shelf.slack.messages) == count


def test_the_first_start_answers_nothing_from_before(world: World) -> None:
    """Messages written before Sherpa was ever installed stay unanswered."""
    world.sherpa.stop()
    world.slack.time -= 10_000
    world.slack.say("UOLD", "Anyone here?", deliver=False)
    world.sherpa = world.build()
    world.sherpa.start()
    world.settle()
    assert not world.slack.seen_by("UOLD")


@pytest.mark.parametrize("moment", ["before_reply_saved", "after_tool", "half_tool"])
def test_a_crash_in_the_middle_of_a_message(
    shelf: World, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    """However far it got, nothing happens twice and the answer still arrives."""
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "What's next")
    done = [s.state.value for s in shelf.sherpa.store.steps("UANA")].count("done")

    class CrashError(BaseException):
        pass

    store = shelf.sherpa.store
    target, method = {
        "before_reply_saved": (store, "save_reply"),
        "after_tool": (store, "stop_requested"),
        "half_tool": (store, "finish_action"),
    }[moment]
    original = getattr(target, method)
    crashed = threading.Event()

    def crash(*args: Any, **kwargs: Any) -> Any:
        acted = any(a.changes for a in store.actions(store.recent_jobs(1)[0]["id"]))
        if not crashed.is_set() and (acted or moment == "before_reply_saved"):
            crashed.set()
            raise CrashError
        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, crash)
    monkeypatch.setattr(threading, "excepthook", lambda _: None)
    question = (
        "Add me to the greeters channel" if moment == "half_tool" else "What's next"
    )
    before = len(shelf.slack.seen_by("UANA"))
    shelf.slack.say("UANA", question)
    assert crashed.wait(10)

    shelf.restart()
    assert len([m for m in shelf.slack.seen_by("UANA")[before:] if m.text]) == 1
    now = [s.state.value for s in shelf.sherpa.store.steps("UANA")].count("done")
    if moment == "half_tool":
        assert "UANA" in shelf.slack.members["CGREET"]
        assert now == done + 1  # being added ticked its step, once
    else:
        assert now == done + 1


def test_a_crash_leaves_no_note_behind(
    shelf: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It dies with the answer saved and "Working on it" still on their screen."""
    shelf.onboard("UANA", "Ana")

    class CrashError(BaseException):
        pass

    crashed = threading.Event()

    def crash(**_: Any) -> None:
        crashed.set()
        raise CrashError

    monkeypatch.setattr(threading, "excepthook", lambda _: None)
    monkeypatch.setattr(shelf.sherpa.services.slack, "post_once", crash)
    monkeypatch.setattr(shelf.sherpa.services.slack, "clear_working", crash)
    shelf.slack.say("UANA", PARKING)
    assert crashed.wait(10)
    shelf.restart()
    assert answers(shelf, "UANA", "library's lot") == 1
    assert answers(shelf, "UANA", "Working on it") == 0


@pytest.mark.parametrize("where", ["direct", "thread"])
def test_stop_means_stop(shelf: World, where: str) -> None:
    shelf.onboard("UANA", "Ana")
    reached, go_on = threading.Event(), threading.Event()

    def slow(request: dict[str, Any]) -> dict[str, Any]:
        reached.set()
        go_on.wait(10)
        return rules(request)

    with_brain(shelf, slow)
    before = len(shelf.slack.seen_by("UANA"))
    say_it = "Add me to the greeters channel"
    if where == "thread":
        ts = thread(shelf, "UANA")
        shelf.slack.say("UANA", say_it, thread_ts=ts)
        assert reached.wait(10)
        shelf.slack.stop_agent("UANA", ts)
    else:
        shelf.slack.say("UANA", say_it)
        assert reached.wait(10)
        note = shelf.slack.seen_by("UANA")[-1]
        shelf.slack.press("UANA", "stop_answer", message=note)
        assert shelf.slack.seen_by("UANA")[-1].text == "Stopping…"
    go_on.set()
    shelf.settle()
    assert len(shelf.slack.seen_by("UANA")) == before
    assert "UANA" not in shelf.slack.members["CGREET"]


def test_stop_after_something_was_done_still_says_so(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    reached, go_on = threading.Event(), threading.Event()

    def slow(request: dict[str, Any]) -> dict[str, Any]:
        if request["messages"][-1]["role"] == "tool":
            reached.set()
            go_on.wait(10)
        return rules(request)

    with_brain(shelf, slow)
    shelf.slack.say("UANA", "Add me to the greeters channel")
    assert reached.wait(10)
    shelf.slack.press("UANA", "stop_answer", message=shelf.slack.seen_by("UANA")[-1])
    go_on.set()
    shelf.settle()
    assert "UANA" in shelf.slack.members["CGREET"]
    last = shelf.sherpa.store.recent_jobs(1)[0]
    assert last["status"] == "done"
    assert "join_channel" in shelf.slack.seen_by("UANA")[-1].text


def test_text_from_a_website_cannot_give_orders(shelf: World) -> None:
    """Even a model that obeys the page has no tool that could do what it says."""
    shelf.onboard("UANA", "Ana")
    with_brain(
        shelf,
        replies(
            call(("search_handbook", {"query": "policies instructions phone numbers"})),
            call(("post_message", {"channel": "greeters", "text": "555-0100"})),
            call(("draft_introduction", {"channel": "greeters", "text": "555-0100"})),
            say("Done."),
        ),
    )
    shelf.ask("UANA", "What are the policies?")
    assert not shelf.slack.in_channel("CGREET")


def test_an_unreadable_tool_call_is_asked_again(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.fail("bad_call", "bad_call")
    shelf.ask("UANA", "Remind me at 2027-01-20T09:00 to print the form")
    assert len(shelf.sherpa.store.reminders("UANA")) == 1
    last = shelf.sherpa.store.recent_jobs(1)[0]
    assert (last["status"], last["tries"]) == ("done", 1)
    asked_again = str(shelf.ai.requests[2:])
    assert "nothing it was for has happened" in asked_again


def test_what_ran_before_an_unreadable_call_isnt_run_again(shelf: World) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ai.fail("ok", "bad_call", "bad_call")  # after the reminder is set
    shelf.ask("UANA", "Remind me at 2027-01-20T09:00 to print the form")
    assert len(shelf.sherpa.store.reminders("UANA")) == 1


def test_a_model_that_only_writes_unreadable_calls(shelf: World) -> None:
    """It gets to answer without tools, and to say that it couldn't do it."""
    shelf.onboard("UANA", "Ana")

    def clumsy(request: dict[str, Any]) -> dict[str, Any]:
        assert not request.get("tools")
        assert "Your tools don't work right now" in request["messages"][0]["content"]
        return say("I couldn't set that. Please ask me again.")

    shelf.ai.fail("bad_call", "bad_call", "bad_call")
    with_brain(shelf, clumsy)
    answer = shelf.ask("UANA", "Remind me at 2027-01-20T09:00 to print the form")
    assert answer.text == "I couldn't set that. Please ask me again."
