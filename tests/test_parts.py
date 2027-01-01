"""The small parts on their own, where the edges matter."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from sherpa import checkup, cli, evals, planning
from sherpa.agent import checks
from sherpa.agent.claims import CHECK
from sherpa.ai.model import Reply, ToolCall
from sherpa.calendar_file import calendar_file, google_calendar_link
from sherpa.clock import is_office_hours, spoken, working_days_between, zone
from sherpa.knowledge.passages import Block, split
from sherpa.knowledge.pdf import UnreadableError, read_pdf
from sherpa.knowledge.website import WebsiteError, read_website
from sherpa.models import Passage, Slot, Step, StepAbout
from tests.simulator.ai import call, say
from tests.simulator.website import WebsiteSimulator, page, pdf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from tests.simulator.world import World

    StartSite = Callable[[dict[str, object]], WebsiteSimulator]

NOW = datetime(2027, 1, 5, 18, 0, tzinfo=UTC)


# --- Plans ---------------------------------------------------------------------


def _steps(*titles: str) -> list[Step]:
    return [Step(id=0, title=t) for t in titles]


def _states(steps: list[Step]) -> str:
    return "".join(
        {"done": "x", "in_progress": ">", "pending": "."}[s.state] for s in steps
    )


def test_a_plan_has_three_to_eight_different_steps() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        planning.new_plan(_steps("A", "a", " A ", "B", ""))
    plan = planning.new_plan(_steps(*"ABCDEFGHIJ"))
    assert [s.id for s in plan] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert _states(plan) == ">......."


def test_steps_finish_in_any_order_with_one_in_progress() -> None:
    plan = planning.new_plan(_steps("A", "B", "C"))
    plan = planning.complete(plan, 2)
    assert _states(plan) == ">x."
    plan = planning.complete(plan, 1)
    assert _states(plan) == "xx>"
    with pytest.raises(ValueError, match="already done"):
        planning.complete(plan, 1)
    with pytest.raises(ValueError, match="no step 9"):
        planning.complete(plan, 9)
    plan = planning.complete(plan, 3)
    assert planning.is_finished(plan)
    assert not planning.is_finished([])


def test_changing_the_rest_keeps_what_is_done_and_the_limit() -> None:
    plan = planning.complete(planning.new_plan(_steps("A", "B", "C")), 1)
    plan = planning.change_remaining(plan, _steps("a", "D", *"EFGHIJ"))
    assert [s.title for s in plan] == ["A", "B", "D", "E", "F", "G", "H", "I"]
    assert _states(plan) == "x>......"
    # Nothing left but the finished and current steps
    assert _states(planning.change_remaining(plan, [])) == "x>"


def test_ticking_and_reopening() -> None:
    steps = [*_steps("A", "B"), Step(id=0, title="Book", about=StepAbout.ORIENTATION)]
    plan = planning.tick(planning.new_plan(steps), StepAbout.ORIENTATION, "Tuesday")
    assert _states(plan) == ">.x" and plan[2].note == "Tuesday"
    assert _states(planning.reopen(plan, StepAbout.ORIENTATION)) == ">.."
    assert planning.tick(plan, StepAbout.CHANNEL) == plan


# --- Checking a reply ----------------------------------------------------------

PASSAGES = {
    1: Passage(1, "Park at the library.", "Visit [us]", "https://r.org/visit"),
    2: Passage(2, "Wear closed shoes.", "Handbook", page=4, kind="file"),
}


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        (
            "At the library [1].",
            "At the library.\n\n_From: [Visit us](https://r.org/visit)_",
        ),
        ("Shoes [2], library [1, 2].", "_From: Handbook, page 4 · [Visit us]"),
        ("Made up [7].", "Made up."),
        ("See https://r.org/visit.", "See https://r.org/visit."),
        ("See https://evil.example/x now", "See (link removed) now"),
        ("See [this](https://evil.example)", "See this"),
        ("Hi <!channel>", "Hi @channel"),
        ("See <https://r.org/visit|our page>", "See [our page](https://r.org/visit)"),
        ("See <https://evil.example/|this>", "See this"),
        ("  ", checks.EMPTY),
        ("[1]", checks.EMPTY),
    ],
)
def test_replies_are_checked(written: str, shown: str) -> None:
    checked = checks.finish(written, passages=PASSAGES, shown="https://r.org/visit")
    assert shown in checked
    assert "[7]" not in checked and "evil" not in checked


# --- Times and calendar files --------------------------------------------------


def test_times_are_read_out_where_the_person_is() -> None:
    assert spoken(NOW, "America/New_York") == "Tuesday, January 5 at 1:00 PM (EST)"
    assert spoken(NOW, "Not/AZone") == "Tuesday, January 5 at 6:00 PM (UTC)"
    assert str(zone("")) == "UTC"


def test_office_hours_and_working_days() -> None:
    la = "America/Los_Angeles"
    assert is_office_hours(NOW, la)
    assert not is_office_hours(NOW + timedelta(hours=7), la)  # 5 PM
    assert not is_office_hours(NOW + timedelta(days=4), la)  # Saturday
    friday = NOW + timedelta(days=3)
    assert working_days_between(friday, friday + timedelta(days=2), la) == 0
    assert working_days_between(friday, friday + timedelta(days=4), la) == 2


def test_the_calendar_file_follows_the_format() -> None:
    slot = Slot(
        id=3,
        starts_at=NOW,
        minutes=90,
        place="210 Mill St; back, door\n" + "é" * 60,
        capacity=5,
    )
    text = calendar_file(slot, user_id="U1", organization="Río, Inc", now=NOW)
    lines = text.split("\r\n")
    assert lines[-1] == "" and "\n" not in text.replace("\r\n", "")
    assert all(len(line.encode()) <= 75 for line in lines)
    whole = text.replace("\r\n ", "")
    assert "DTSTART:20270105T180000Z" in whole and "DTEND:20270105T193000Z" in whole
    assert "SUMMARY:Río\\, Inc volunteer orientation" in whole
    assert "LOCATION:210 Mill St\\; back\\, door\\n" in whole

    # The same booking keeps its id and counts up, so calendars replace the old one
    later = calendar_file(
        slot,
        user_id="U1",
        organization="",
        now=NOW + timedelta(hours=1),
        cancelled=True,
    )
    uid = next(x for x in lines if x.startswith("UID:"))
    assert uid in later and "STATUS:CANCELLED" in later

    def sequence(ics: str) -> int:
        return int(ics.split("SEQUENCE:")[1].split("\r\n")[0])

    assert sequence(later) > sequence(text)
    assert "dates=20270105T180000Z%2F20270105T193000Z" in google_calendar_link(
        slot, organization="R & Co"
    )


# --- Reading documents ---------------------------------------------------------


def test_passages_stay_small_and_keep_their_heading() -> None:
    long = "This is a sentence about lifting boxes safely. " * 40
    parts = split(
        [Block("Safety", is_heading=True), Block(long), Block("  "), Block("End.")]
    )
    assert len(parts) > 1
    assert all(p.startswith("Safety\n") and len(p) < 1000 for p in parts)
    unbroken = split([Block("x" * 2000)])
    assert "".join(unbroken) == "x" * 2000 and max(map(len, unbroken)) <= 900
    assert split([Block("Only a heading", is_heading=True)]) == []


def test_pdfs() -> None:
    pages = read_pdf(pdf("First", "Badges are in the drawer."))
    assert [n for _, n in pages] == [1, 2]
    with pytest.raises(UnreadableError, match="doesn't open"):
        read_pdf(b"%PDF-1.4 broken")
    with pytest.raises(UnreadableError, match="scan"):
        read_pdf(pdf(""))
    with pytest.raises(UnreadableError, match="larger"):
        read_pdf(b"x" * (20 * 1024 * 1024 + 1))


@pytest.fixture
def site() -> Iterator[StartSite]:
    running: list[WebsiteSimulator] = []

    def start(pages: dict[str, object]) -> WebsiteSimulator:
        running.append(WebsiteSimulator(pages))
        return running[-1]

    yield start
    for simulator in running:
        simulator.close()


def _read(simulator: WebsiteSimulator, **options: int) -> dict[str, str]:
    pages = read_website(simulator.url, allow_private=True, pause=0, **options)
    return {
        p.url.removeprefix(simulator.url) or "/": " ".join(t for t, _ in p.passages)
        for p in pages
    }


def test_robots_txt_is_respected(site: StartSite) -> None:
    simulator = site(
        {
            "/robots.txt": ("text/plain", "User-agent: *\nDisallow: /staff"),
            "/": page("Home", "Hello.", links=("/staff", "/about")),
            "/staff": page("Staff", "Alarm code."),
            "/about": page("About", "We help."),
        }
    )
    assert set(_read(simulator)) == {"/", "/about"}
    assert "/staff" not in simulator.visits

    closed = site(
        {
            "/robots.txt": ("text/plain", "User-agent: *\nDisallow: /"),
            "/": page("Home", "Hello."),
        }
    )
    with pytest.raises(WebsiteError, match="robots"):
        _read(closed)


def test_loops_other_sites_and_the_page_limit(
    site: StartSite,
) -> None:
    links = (
        "/",
        "/a/",
        "/a",
        "/a#top",
        "https://elsewhere.example/",
        "/photo.jpg",
        "mailto:x@y.z",
    )
    simulator = site(
        {
            "/": page("Home", "Hello.", links=links),
            "/a": page("A", "Page A.", links=("/", "/b")),
            "/a/": ("redirect", "/a"),
            "/b": page("B", "Page B.", links=("/c",)),
            "/c": page("C", "Page C."),
        }
    )
    assert set(_read(simulator)) == {"/", "/a", "/b", "/c"}
    assert "/photo.jpg" not in simulator.visits
    assert len(_read(simulator, max_pages=2)) == 2


def test_what_counts_as_text(site: StartSite) -> None:
    home = (
        "<html><body><nav><p>Menu</p></nav><div>Bare words<p>Para</p></div>"
        "<ul><li><p>In a list</p></li></ul><script>var x</script>"
        "<footer><p>Call 555 0100</p></footer><a href='/2'>more</a></body></html>"
    )
    second = (
        "<html><body><p>Second</p><footer><p>Call 555 0100</p></footer></body></html>"
    )
    read = _read(site({"/": home, "/2": second}))
    assert read["/"].count("In a list") == 1 and read["/"].count("Para") == 1
    assert "Bare words" in read["/"] and "555 0100" in read["/"]
    assert "Menu" not in read["/"] and "var x" not in read["/"]
    assert read["/2"] == "Second"


@pytest.mark.parametrize(
    "address",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://10.0.0.4/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://0.0.0.0/",
        "http://100.64.0.1/",
    ],
)
def test_private_addresses_are_refused(address: str) -> None:
    with pytest.raises(WebsiteError, match="private network"):
        read_website(address, pause=0)


def test_a_redirect_into_a_private_network_is_refused() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "93.184.215.14", "it must never be asked"
        return httpx.Response(302, headers={"Location": "http://192.168.1.1/"})

    client = httpx.Client(transport=httpx.MockTransport(answer), follow_redirects=True)
    with pytest.raises(WebsiteError, match="private network"):
        read_website("http://93.184.215.14/", client=client, pause=0)


# --- The evals -----------------------------------------------------------------


class _Model:
    """Says the same thing whatever it's asked, and notes which tools it could use."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.offered: set[str] = set()

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        if messages[0]["content"] == CHECK:
            return Reply("0")
        self.offered |= {t["function"]["name"] for t in tools}
        return self.replies.pop(0) if self.replies else Reply(text="Hello.")


@pytest.mark.parametrize("case", evals.load_cases(), ids=lambda c: c["name"])
def test_every_case_can_be_passed_and_failed(case: dict[str, Any]) -> None:
    """The scene is set, the tools it wants are on offer, and silence isn't a pass."""
    model = _Model()
    result = evals.run_case(model, case)
    assert not any("Error" in p for p in result.problems), result.problems
    assert set(case["expect"].get("tools", [])) <= model.offered
    if set(case["expect"]) & {"tools", "says", "steps", "has_source"}:
        assert not result.passed


def test_a_right_answer_passes_and_a_wrong_one_says_why() -> None:
    case = next(c for c in evals.load_cases() if c["name"] == "parking")
    right = evals.run_case(_Model(Reply("In the library's lot [1].")), case)
    assert right.passed, right.problems

    # The number may also come from a search the model asked for
    lookup = ToolCall("1", "search_handbook", '{"query": "gloves lifting warehouse"}')
    searched = _Model(Reply(tool_calls=(lookup,)), Reply("At the library [1][5]."))
    result = evals.run_case(searched, case)
    assert result.passed and result.tools == ["search_handbook"]
    wrong = evals.run_case(_Model(Reply("At the station.")), case)
    assert "names no source" in wrong.problems


def test_results_are_saved_and_compared(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    look = ToolCall("1", "search_handbook", '{"query": "park library lot"}')
    answer = Reply("In the library's lot [1].")
    right = _Model(answer, Reply(tool_calls=(look,)), answer)
    options: dict[str, Any] = {"only": "parking", "parallel": 1}
    assert evals.run_evals(right, name="good", out=good, **options) == 0
    assert evals.run_evals(_Model(), name="bad", out=bad, **options) == 1
    capsys.readouterr()
    table = evals.compare([bad, good]).splitlines()
    assert table[2].startswith("| good | 2 of 2 | not run |")
    assert "**0 of 2**" in table[3]


# --- The command line ----------------------------------------------------------


def _command(world: World, monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    """Run ``sherpa ...`` with the world's settings instead of a .env file."""
    monkeypatch.setattr(cli, "Settings", lambda **_: world.settings)
    return cli.main(list(arguments))


def _capable(request: dict[str, Any]) -> dict[str, Any]:
    """Gets both of the check's questions right."""
    messages = request["messages"]
    if messages[-1]["role"] == "tool":
        return say("You'll get your reminder tomorrow at nine.")
    if "park" in messages[-1]["content"]:
        number = re.search(r"\[(\d+)\] From Where and when", messages[0]["content"])
        assert number, "the first look found nothing"
        return say(f"In the library's lot [{number[1]}].")
    return call(("set_reminder", {"at": "2027-01-06T09:00", "text": "Print the form"}))


def test_check_says_what_works_and_what_does_not(
    shelf: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shelf.ai.brain = _capable
    assert _command(shelf, monkeypatch, "check") == 0
    assert capsys.readouterr().out.count("✓") == 5

    monkeypatch.setattr(checkup, "TOO_SLOW", 0)
    assert _command(shelf, monkeypatch, "check") == 1
    assert "Try a smaller model" in capsys.readouterr().out

    shelf.ai.brain = lambda _: say("I'm ready!")
    shelf.settings.slack_app_token = "xoxb-swapped"
    shelf.settings.slack_bot_token = "xoxb-wrong"
    assert _command(shelf, monkeypatch, "check") == 1
    out = capsys.readouterr().out
    assert "got an easy question wrong" in out
    assert "doesn't start with xapp-" in out
    assert "Slack refused it (invalid_auth)" in out
    shelf.slack.refused.clear()  # that refusal was the point


def test_check_names_a_wrong_ai_setting(
    shelf: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shelf.settings.ai_provider = "gemini"
    assert _command(shelf, monkeypatch, "check") == 1
    assert "AI: AI_API_KEY is missing, and gemini needs one" in capsys.readouterr().out


def test_run_without_keys_says_which(
    shelf: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shelf.settings.slack_app_token = ""
    assert _command(shelf, monkeypatch, "run") == 1
    assert "Set SLACK_APP_TOKEN in .env first" in capsys.readouterr().out


def test_the_link_holds_the_whole_app(
    shelf: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _command(shelf, monkeypatch, "link") == 0
    link = capsys.readouterr().out.strip()
    query = parse_qs(urlparse(link).query)
    assert json.loads(query["manifest_json"][0]) == checkup.manifest()

    assert _command(shelf, monkeypatch, "link", "--plain") == 0
    plain = capsys.readouterr().out
    assert "agent_view" not in plain and "assistant%3Awrite" not in plain


def test_the_trace_has_no_message_text(
    shelf: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shelf.onboard("UANA", "Ana")
    shelf.ask("UANA", "Where can I park my purple van?")
    assert _command(shelf, monkeypatch, "trace", "3") == 0
    out = capsys.readouterr().out
    assert "search_handbook: 1 passages" in out and "3 model calls" in out
    assert "purple" not in out


def test_the_demo_plays_to_the_end(
    shelf: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _command(shelf, monkeypatch, "demo") == 0
    out = capsys.readouterr().out
    assert "UANA is now in #greeters" in out and "orientation.ics" in out
    assert "didn't work" not in out and "went wrong" not in out
    assert "From: " in out


@pytest.mark.parametrize("address", ["", "https://ai.example.com/v1"])
def test_chatting_in_the_terminal(
    address: str,
    shelf: World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = iter(["Hello there", ""])

    def type_line(_: str) -> str:
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", type_line)
    monkeypatch.setenv("AI_BASE_URL", address)  # as in .env, for another provider
    assert _command(shelf, monkeypatch, "chat") == 0
    assert "Which role are you joining?" in capsys.readouterr().out
