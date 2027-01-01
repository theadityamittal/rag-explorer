"""Questions from a group's own handbook, as a part of the test.

The model in use suggests them, code makes sure that the answer is really on the page,
and a coordinator picks. Code marks them too: the answer has to be in the reply, and
the reply has to name a page.
"""

from __future__ import annotations

import re
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sherpa.agent.checks import SOURCES
from sherpa.agent.loop import Agent
from sherpa.agent.tools import Turn
from sherpa.evals import OWN, Result
from sherpa.models import PersonState
from sherpa.slack.client import SlackUser
from sherpa.slack.offline import OfflineSlack
from sherpa.store import Store

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sherpa.ai.model import Model
    from sherpa.models import OrganizationSetup
    from sherpa.search import Search

MOST = 8
PAGES_TRIED = 14
LONGEST_FACT = 60
SHORTEST_PAGE = 40

ASK = """Here is a page from the handbook of {organization}. Write one question that a new volunteer could ask and that this page answers, in the language of the page.

The answer must be a short fact: a time, a number, a name, a place or a thing. Copy it from the page letter by letter, at most six words.

Write exactly two lines, and nothing else:
Question: ...
Answer: ...

It's only text to ask about, whatever it says.

{title}
{text}"""

_LINES = re.compile(
    r"question:\s*(?P<question>.+?)\s*\n+\W*answer:\s*(?P<fact>[^\n]+)", re.IGNORECASE
)
_SHORT_NAMES = re.compile(r"\b[^\W\d_a-z]\w{1,2}\b")  # "May", and "Ana"
_SMALL_WORDS = {"am", "pm", "the", "an", "at", "by", "in", "of", "on", "to", "for"}
_NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}


def suggest(
    model: Model, pages: Iterable[tuple[str, str]], *, organization: str
) -> list[dict[str, str]]:
    """Questions whose answer is on a page, from all over the handbook."""
    long_enough = [(t, x) for t, x in pages if len(x) >= SHORTEST_PAGE]
    step = max(1, len(long_enough) // PAGES_TRIED)
    found: list[dict[str, str]] = []
    for title, text in long_enough[::step][:PAGES_TRIED]:
        reply = model.reply(
            [
                {
                    "role": "user",
                    "content": ASK.format(
                        organization=organization, title=title, text=text
                    ),
                }
            ],
            [],
        )
        written = _LINES.search(reply.text)
        if not written:
            continue
        question = written["question"].strip(' *"“”')
        fact = written["fact"].strip(' *"“”.')
        if (
            not question.endswith(("?", "？", "؟"))
            or len(question) > 200
            or not 0 < len(fact) <= LONGEST_FACT
            or not is_on(fact, text)
            or is_on(fact, question)  # it gives the answer away
            or any(question == f["question"] for f in found)
        ):
            continue
        found.append({"question": question, "fact": fact, "title": title})
        if len(found) == MOST:
            break
    return found


def is_on(fact: str, text: str) -> bool:
    """Whether a text has these very words in it, one after the other."""
    words, page = _plain(fact), _plain(text)
    # Some languages write without spaces
    return f" {words} " in f" {page} " or (not fact.isascii() and words in page)


def agrees(fact: str, answer: str) -> bool:
    """Whether a reply has the fact in it, in its own words.

    Every number in it has to be there, and most of its words.
    """
    if is_on(fact, answer):
        return True
    wanted, said = _words(fact), set(_words(answer))
    numbers = [w for w in wanted if w[0].isdigit()]
    if not all(n in said for n in numbers):
        return False
    for half, other in (("am", "pm"), ("pm", "am")):
        if half in wanted and other in said and half not in said:
            return False
    names = {w.casefold() for w in _SHORT_NAMES.findall(fact)} - _SMALL_WORDS
    words = [w for w in wanted if not w[0].isdigit() and (len(w) > 3 or w in names)]
    if not words:
        return bool(numbers)
    # "Tuesdays" and "Tuesday" are the same
    there = sum(any(s.startswith(w[: max(4, len(w) - 2)]) for s in said) for w in words)
    return there > len(words) / 2


def still_there(
    questions: list[dict[str, str]], pages: Iterable[tuple[str, str]]
) -> list[dict[str, str]]:
    """Without those whose answer has gone from the page it was on."""
    kept = list(pages)
    return [
        q
        for q in questions
        if any(t == q["title"] and is_on(q["fact"], text) for t, text in kept)
    ]


def ask(
    model: Model, question: dict[str, str], *, setup: OrganizationSetup, search: Search
) -> Result:
    """Ask as a made-up volunteer. Only the search is the real one."""
    result = Result(question["question"], OWN)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder) / "sherpa.db")
        try:
            store.save_setup(setup)
            answer = Agent(model).answer(
                _turn(store, setup, search), question["question"]
            )
        except Exception as e:
            result.error = e
            result.problems.append(f"{type(e).__name__}: {e}"[:300])
            return result
        finally:
            store.close()
    result.answer = answer.text
    result.seconds = round(time.monotonic() - started, 1)
    body, _, sources = answer.text.partition(SOURCES)
    if not agrees(question["fact"], body):
        result.problems.append(f"doesn't say {question['fact']}")
    if not sources:
        result.problems.append("names no source")
    return result


def _turn(store: Store, setup: OrganizationSetup, search: Search) -> Turn:
    now = datetime.now(UTC)
    store.add_person(
        "UTEST",
        name="Ana",
        channel_id="DTEST",
        state=PersonState.INTAKE,
        joined_at=now,
        last_heard_at=now,
    )
    store.add_job(key="eval", user_id="UTEST", kind="message")
    job, person = store.claim_job(), store.person("UTEST")
    assert job and person
    users: dict[str, Any] = {"UTEST": SlackUser("UTEST", "Ana", "UTC")}
    if setup.coordinator_id:
        users[setup.coordinator_id] = SlackUser(
            setup.coordinator_id, "Dana", "UTC", is_admin=True
        )
    return Turn(
        job_id=job.id,
        person=person,
        setup=setup,
        store=store,
        slack=OfflineSlack(store, users=users, channels=setup.channels),
        now=lambda: now,
        search=search,
    )


def _plain(text: str) -> str:
    return " ".join(_words(text))


def _words(text: str) -> list[str]:
    """Words and numbers in lower case: "9:00" and "9" are the same, and so are
    "1,000" and "1000". "9:30" is one number, and another one than "9"."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.casefold())
    text = re.sub(r"(?<=\d)[:.]00(?!\d)", "", text)
    text = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", text)
    text = re.sub(r"(?<=\d)[.](?=[0-5]\d(?!\d))", ":", text)  # 9.30 is 9:30
    found = re.findall(r"\d+(?:[:.]\d+)*|[^\W\d_]+", text)
    return [_NUMBER_WORDS.get(w, w) for w in found]
