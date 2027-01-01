"""Search by meaning and by words, and which companies get what."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from sherpa.ai.model import AIError
from sherpa.ai.search_models import search_choice
from sherpa.evals.searching import NOT_THERE, score
from sherpa.search import Search
from sherpa.settings import Settings
from sherpa.store import Store
from sherpa.vectors.own_file import OwnFile
from tests.simulator.ai import say
from tests.simulator.world import COORDINATOR, World, elsewhere

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sherpa.ai.search_models import Passage


@pytest.fixture
def smart(tmp_path: Path) -> Iterator[World]:
    """A food shelf that searches by meaning too."""
    with World(tmp_path, by_meaning=True) as world:
        world.set_up()
        world.pass_time(minutes=1)
        assert world.sherpa.services.search.is_by_meaning()
        yield world
        world.check()


def titles(world: World, question: str) -> list[str]:
    return [p.title for p in world.sherpa.services.search.find(question)]


# --- Finding -------------------------------------------------------------------


class Recorded:
    """EmbeddingGemma's real vectors for the questions in ``sherpa eval --search``."""

    name = "recorded"

    def __init__(self) -> None:
        path = Path(__file__).parent / "embeddinggemma.json"
        self._saved = json.loads(path.read_text())

    def _vector(self, key: str) -> list[float]:
        packed = base64.b64decode(self._saved[key])
        return [float(b - 256 if b > 127 else b) for b in packed]

    def embed_question(self, text: str, *, timeout: float) -> list[float]:
        return self._vector(f"question {text}")

    def embed_passages(self, passages: list[Passage]) -> list[list[float]]:
        return [self._vector(f"passage {p.title}") for p in passages]


def test_a_real_search_model_finds_far_more_than_words() -> None:
    words, meaning = score(None), score(Recorded())
    assert meaning["in its words"]["first"] >= 8
    assert words["in other words"]["found"] <= 4
    assert meaning["in other words"]["found"] >= 18
    assert words["in another language"]["found"] <= 2
    assert meaning["in another language"]["found"] >= 15
    # and it's no surer than words of what isn't there
    assert meaning[NOT_THERE]["sure"] <= words[NOT_THERE]["sure"]


def test_other_words_and_languages(smart: World) -> None:
    assert not smart.sherpa.store.search("¿Dónde aparco el coche?")
    found = smart.sherpa.services.search.find("¿Dónde aparco el coche?")
    assert "park" in found[0].text.casefold()


def test_reading_again_makes_no_vector_twice(smart: World) -> None:
    before = len(smart.ai.embedded)
    smart.slack.open_home(COORDINATOR)
    smart.slack.press(COORDINATOR, "read_website")
    smart.settle()
    smart.pass_time(minutes=1)
    # only the questions that measure how near is near
    assert len(smart.ai.embedded) - before == 20
    assert smart.sherpa.services.search.is_by_meaning()


def test_what_is_removed_leaves_no_vector(smart: World) -> None:
    store = smart.sherpa.store
    store.save_source(
        kind="pdf", name="a.pdf", title="Ladders", passages=[("Climb with care.", 1)]
    )
    assert "Ladders" in titles(smart, "climb")  # by its words, before it has a vector
    smart.pass_time(minutes=1)
    assert "Ladders" in titles(smart, "escalera")
    (source,) = (s for s in store.sources() if s["title"] == "Ladders")
    store.remove_source(source["id"])
    assert "Ladders" not in titles(smart, "escalera")  # at once
    smart.pass_time(minutes=1)
    space = store._one("SELECT DISTINCT space FROM vectors")
    assert space
    assert store.vector_ids(space["space"]) == store.texts().keys()


def test_words_answer_while_the_search_model_is_away(smart: World) -> None:
    smart.ai.cannot_embed = True
    assert "park" in str(smart.sherpa.services.search.find("Where is parking?"))
    assert not smart.sherpa.services.search.is_by_meaning()
    home = str(smart.slack.open_home(COORDINATOR))
    assert "by words, because of this" in home
    smart.ai.cannot_embed = False


def test_an_emptied_database_is_filled_again(smart: World) -> None:
    smart.sherpa.store._run("DELETE FROM vectors")
    assert titles(smart, "parking")
    smart.pass_time(minutes=1)
    assert titles(smart, "coche")


def test_a_fill_that_dies_goes_on_where_it_was(tmp_path: Path) -> None:
    class Dies(Recorded):
        left = 1

        def embed_passages(self, passages: list[Passage]) -> list[list[float]]:
            if not self.left:
                raise AIError("gone")
            self.left -= 1
            return [[1.0, float(len(p.text))] for p in passages]

        def embed_question(self, text: str, *, timeout: float) -> list[float]:
            return [1.0, float(len(text))]

    store = Store(tmp_path / "sherpa.db")
    passages: list[tuple[str, int | None]] = [("x" * n, n) for n in range(1, 451)]
    store.save_source(kind="pdf", name="a", title="A", passages=passages)
    model, now = Dies(), 0.0
    search = Search(store, model, lambda s: OwnFile(store, s), clock=lambda: now)
    assert search.fill()  # 200 done, more to do
    assert not search.fill()
    assert store.get("search_problem") == "gone"
    model.left = 2
    assert not search.fill(), "it rests after a failure"
    now = 61
    assert search.fill()
    assert not search.fill()
    assert search.is_by_meaning()
    assert store.get("search_problem") == ""
    assert not search.needs_filling()


def test_the_model_is_told_what_is_only_related(smart: World) -> None:
    store = smart.sherpa.store
    saved = store.get("search")
    store.set("search", {**saved, "low": 0.01, "high": 0.99})
    smart.onboard("UANA", "Ana")
    smart.ai.requests.clear()
    smart.ask("UANA", "coche")
    assert "It may only be related" in smart.ai.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, ("ollama", "embeddinggemma", "")),
        (
            {"ai_provider": "gemini", "ai_api_key": "k"},
            ("gemini", "gemini-embedding-001", "k"),
        ),
        ({"search_provider": "off"}, None),
        ({"ai_provider": "compatible", "ai_base_url": "http://x"}, None),
        (
            {"search_provider": "openai", "search_api_key": "s", "ai_api_key": "no"},
            ("openai", "text-embedding-3-small", "s"),
        ),
    ],
)
def test_which_search_model(
    values: dict[str, Any], expected: tuple[str, str, str] | None
) -> None:
    found = search_choice(Settings(_env_file=None, **values))
    assert (found and (found.provider, found.model, found.api_key)) == expected


# --- Which companies get what --------------------------------------------------


def test_a_new_company_waits_for_a_coordinator(tmp_path: Path) -> None:
    with World(tmp_path, ai_api_key="first") as world:  # so the old AI can't go on
        world.set_up()
        world.onboard("UANA", "Ana")
        world.settings = world.settings.model_copy(
            update={"ai_base_url": elsewhere(world.ai)}
        )
        world.restart()
        world.ai.requests.clear()
        assert "I'm paused until a coordinator" in world.ask("UANA", "Hi!").text
        count = len(world.slack.seen_by("UANA"))
        world.ask("UANA", "Are you there?")
        assert len(world.slack.seen_by("UANA")) == count, "told once is enough"
        world.join("UBEN", "Ben")
        assert "Ben" in world.slack.seen_by("UBEN")[-1].text, "needs no model"
        assert not world.ai.requests

        world.pass_time(minutes=1)
        asked = world.slack.seen_by(COORDINATOR)[-1]
        assert "I keep people's messages" in str(asked.blocks)
        world.slack.press("UANA", "allow_place", message=asked)
        world.settle()
        assert not world.ai.requests, "only a coordinator can allow it"

        world.ai.brain = lambda _: say("Here I am again.")
        world.slack.press(COORDINATOR, "allow_place", message=asked)
        world.settle()
        said = [m.text for m in world.slack.seen_by("UANA")]
        assert sum("Here I am again." in t for t in said) == 2
        world.check()


def test_deleting_works_while_messages_wait(tmp_path: Path) -> None:
    with World(tmp_path, ai_api_key="first") as world:  # so the old AI can't go on
        world.set_up()
        world.onboard("UANA", "Ana")
        world.settings = world.settings.model_copy(
            update={"ai_base_url": elsewhere(world.ai)}
        )
        world.restart()
        world.ask("UANA", "Something private")
        world.ask("UANA", "delete my data")
        world.slack.press(
            "UANA", "delete_my_data", message=world.slack.seen_by("UANA")[-1]
        )
        world.settle()
        person = world.sherpa.store.person("UANA")
        assert person and not (person.name or person.facts)
        jobs = world.sherpa.store._all("SELECT payload, status FROM inbox")
        assert "Something private" not in str([dict(j) for j in jobs])
        assert "held" not in [j["status"] for j in jobs]


def test_an_older_database_keeps_the_ai_it_had(tmp_path: Path) -> None:
    with World(tmp_path) as world:
        world.settings = world.settings.model_copy(
            update={"ai_base_url": elsewhere(world.ai)}
        )
        world.restart()
        world.set_up()
        store = world.sherpa.store
        store._run("DELETE FROM settings WHERE name = 'places'")  # as before
        world.restart()
        world.onboard("UANA", "Ana")
        assert "paused" not in str([m.text for m in world.slack.seen_by("UANA")])
