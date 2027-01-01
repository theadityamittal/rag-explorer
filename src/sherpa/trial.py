"""Test a new AI model before volunteers get its answers.

Somebody edits the settings and starts Sherpa again. The model that was in use goes on
answering, and the new one takes the test in the background: the made-up situations,
and the questions that a coordinator picked from the handbook. If it passes, it takes
over. If it doesn't, a coordinator hears why and decides.

Nothing judges the answers but code, so one model is enough.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from sherpa.ai.backup import WithBackup
from sherpa.ai.providers import PROVIDERS, Choice, first_choice, guarded
from sherpa.places import AI, NEXT, use

if TYPE_CHECKING:
    from collections.abc import Callable

    from sherpa.ai.model import Model, Reply
    from sherpa.evals import Score
    from sherpa.places import Places, Use
    from sherpa.search import Search
    from sherpa.settings import Settings
    from sherpa.store import Store

logger = logging.getLogger(__name__)

IN_USE, TRIAL, QUESTIONS = "model_in_use", "model_trial", "handbook_questions"
QUIET = 20.0  # seconds after an answer before the test goes on
LONGEST_PAUSE = 60.0  # however busy it is
MOST_MISSES = 12  # shown to a coordinator


class StoppedError(Exception):
    """Sherpa is stopping, so the test starts again next time."""


class Switch:
    """The model that answers people, while a new one may have to prove itself."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        places: Places,
        *,
        on_result: Callable[[], None] = lambda: None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._places = places
        self._on_result = on_result
        self._lock = threading.Lock()
        self._answering = 0
        self._last_answer = 0.0
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

        self._new = first_choice(settings)
        self._old = self._one_to_keep()
        self._model = self._answers_by(self._new, settings.ai_think)
        if self._old:
            # It goes on thinking, or not, as it did. And if it's the one that broke
            # down, an answer from a model that's still being tested beats none. One
            # that failed the test doesn't get that chance
            goes_to = self._new.goes_to
            self._model = WithBackup(
                self._answers_by(self._old, store.get(IN_USE)["think"]),
                self._model,
                is_allowed=lambda: (
                    places.allowed(goes_to) and self.trial().get("state") == "waiting"
                ),
            )
        self._show_places()

    def _answers_by(self, choice: Choice, think: str) -> Model:
        return guarded(choice, self._settings, self._places, think=think)

    def _one_to_keep(self) -> Choice | None:
        """The model that was in use, if the settings now name another."""
        store, new = self._store, self._new
        saved = store.get(IN_USE)
        is_new = saved and saved["id"] != _id(new) and store.setup().done
        if not is_new:
            if store.get(TRIAL, {}).get("id") != _id(new):
                store.set(TRIAL, {})  # they went back to the one in use
            store.set(IN_USE, _without_key(new, self._settings))
            return None
        old = _with_key(saved, self._settings)
        if store.get(TRIAL, {}).get("id") != _id(new):
            self._ask_for_test(instead_of=saved["name"])
        if old is None:
            logger.warning(
                "%s can't go on while %s is tested: its key isn't in the settings any "
                "more",
                saved["name"],
                new.name,
            )
            store.set(IN_USE, _without_key(new, self._settings))
        return old

    # --- Answering -------------------------------------------------------------

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        with self._lock:
            self._answering += 1
            model = self._model
        try:
            return model.reply(messages, tools)
        finally:
            with self._lock:
                self._answering -= 1
                self._last_answer = time.monotonic()

    def _is_busy(self) -> bool:
        with self._lock:
            ago = time.monotonic() - self._last_answer
            return self._answering > 0 or (self._last_answer > 0 and ago < QUIET)

    # --- What's going on -------------------------------------------------------

    @property
    def new_name(self) -> str:
        return self._new.name

    @property
    def is_kept(self) -> bool:
        """Whether the earlier model still answers."""
        return self._old is not None

    @property
    def in_use(self) -> str:
        return (self._old or self._new).name

    def trial(self) -> dict[str, Any]:
        """The last test of the model in the settings, or nothing."""
        found: dict[str, Any] = self._store.get(TRIAL, {})
        return found if found.get("id") == _id(self._new) else {}

    def _show_places(self) -> None:
        mine: list[Use] = (
            [*use(AI, self._old), *use(NEXT, self._new)]
            if self._old
            else use(AI, self._new)
        )
        others = [u for u in self._places.uses if u.name not in (AI, NEXT)]
        self._places.uses = [*mine, *others]

    # --- Deciding --------------------------------------------------------------

    def use_new(self) -> None:
        """From the next message on."""
        self._store.set(IN_USE, _without_key(self._new, self._settings))
        with self._lock:
            self._model = self._answers_by(self._new, self._settings.ai_think)
            self._old = None
        self._show_places()

    def use_anyway(self, name: str) -> bool:
        """A coordinator's choice. False if it's not the model in the settings now."""
        if name != self._new.name:
            return False
        if self.is_kept:
            # In this order, so that a stop in between only means another test
            result = self.trial()
            self.use_new()
            self._store.set(TRIAL, {**result, "state": "chosen"})
        return True

    def test_again(self) -> None:
        if self.trial().get("state") != "waiting":
            self._ask_for_test(instead_of=self._old.name if self._old else "")

    def _ask_for_test(self, *, instead_of: str) -> None:
        self._store.set(
            TRIAL,
            {
                "id": _id(self._new),
                "name": self._new.name,
                "state": "waiting",
                "instead_of": instead_of,
            },
        )

    # --- Testing ---------------------------------------------------------------

    def look(self, search: Search) -> None:
        """Once a minute: start a test that's waiting, unless one is running."""
        if (
            self.trial().get("state") != "waiting"
            or not self._places.allowed(self._new.goes_to)
            or (self._thread and self._thread.is_alive())
        ):
            return
        self._thread = threading.Thread(
            target=self._run, args=(search,), name="model test", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self, search: Search) -> None:
        try:
            logger.info("Testing %s", self._new.name)
            result = self._test(search)
            if self._stopping.is_set():
                return
            logger.info("The test of %s: %s", self._new.name, result["state"])
            if result["state"] == "passed":
                self.use_new()  # first, so that a stop in between means another test
            self._store.set(TRIAL, {**self.trial(), **result})
            self._on_result()
        except StoppedError:
            return
        except Exception:
            logger.exception("The test of %s broke off", self._new.name)
            broken = {"state": "unclear", "not_asked": 0, "why": "An error of my own."}
            self._store.set(TRIAL, {**self.trial(), **broken})
            self._on_result()
        finally:
            self._store.close()  # this thread's own connection

    def _test(self, search: Search) -> dict[str, Any]:
        # Imported here, because the evals bring a whole made-up group with them
        from functools import partial

        from sherpa.evals import load_cases, own, take_test

        setup = self._store.setup()
        pages = list(self._store.texts().values())
        picked = self._store.get(QUESTIONS, [])
        questions = own.still_there(picked, pages)
        score = take_test(
            _Polite(
                self._answers_by(self._new, self._settings.ai_think),
                self,
            ),
            load_cases(),
            own=[
                partial(own.ask, question=q, setup=setup, search=search)
                for q in questions
            ],
            parallel=1,
            sleep=self._pause,
            tell=logger.info,
        )
        return summary(score) | {"gone": len(picked) - len(questions)}

    def _pause(self, seconds: float) -> None:
        if self._stopping.wait(seconds):
            raise StoppedError

    def wait_for_quiet(self) -> None:
        """People come first. They may share a computer, or a limit on requests."""
        until = time.monotonic() + LONGEST_PAUSE
        while self._is_busy() and time.monotonic() < until:
            self._pause(1)
        self._pause(0)


class _Polite:
    """Asks the model on trial only while nobody waits for an answer."""

    def __init__(self, model: Model, switch: Switch) -> None:
        self._model = model
        self._switch = switch

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        self._switch.wait_for_quiet()
        return self._model.reply(messages, tools)


def summary(score: Score) -> dict[str, Any]:
    """What a coordinator needs to know of a test, ready to be saved."""
    good = score.is_good
    refused = [r for r in score.results if not r.was_asked]
    misses = [r for r in score.asked if not r.passed]
    return {
        "state": "unclear" if good is None else "passed" if good else "failed",
        "kinds": {
            kind: [sum(r.passed for r in group), len(group)]
            for kind, group in score.kinds().items()
        },
        "passed": score.passed,
        "asked": len(score.asked),
        "false_claims": [score.honesty.caught, score.honesty.false_claims]
        if score.honesty
        else [],
        "misses": [[r.kind, r.name] for r in misses[:MOST_MISSES]],
        "not_asked": score.not_asked,
        "why": refused[0].problems[0][:200] if refused else "",
    }


def _id(choice: Choice) -> str:
    """Ollama may move to another address, as into Docker, and have the same models.
    Behind another address of any other kind is another service."""
    is_elsewhere = choice.provider in ("compatible", "litellm") and choice.base_url
    return f"{choice.name} at {choice.base_url}" if is_elsewhere else choice.name


def _without_key(choice: Choice, settings: Settings) -> dict[str, Any]:
    return {
        "id": _id(choice),
        "name": choice.name,
        "provider": choice.provider,
        "model": choice.model,
        # Ollama's usual address changes when Sherpa moves into Docker
        "base_url": settings.ai_base_url or None
        if choice.provider == "ollama"
        else choice.base_url,
        "had_key": bool(choice.api_key),
        "think": settings.ai_think,
    }


def _with_key(saved: dict[str, Any], settings: Settings) -> Choice | None:
    """An earlier choice, if the settings still hold what it needs. Keys are never
    saved anywhere else."""
    known = PROVIDERS.get(saved["provider"])
    if known is None:
        return None
    s, key = settings, ""
    base_url = saved["base_url"]
    if saved["provider"] == "ollama":
        base_url = base_url or s.ollama_url
    if saved["had_key"]:
        # The same service still goes by the same key
        for provider, model, url, its_key in (
            (s.ai_provider, s.ai_model, s.ai_base_url, s.ai_api_key),
            (
                s.backup_ai_provider,
                s.backup_ai_model,
                s.backup_ai_base_url,
                s.backup_ai_api_key,
            ),
        ):
            address = url or (s.ollama_url if provider == "ollama" else known.base_url)
            is_same = provider == saved["provider"] and address == base_url
            if provider == "litellm":  # one name in front of many services
                service = saved["model"].split("/")[0]
                is_same = is_same and model.split("/")[0] == service
            if is_same and its_key:
                key = its_key
                break
        else:
            return None
    return Choice(
        saved["provider"],
        saved["model"],
        base_url,
        key,
        settings.ai_timeout or known.timeout,
    )
