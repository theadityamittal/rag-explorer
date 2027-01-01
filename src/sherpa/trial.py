"""Test a new AI model before volunteers get its answers.

Somebody edits the settings and starts Sherpa again. The model that was in use goes on
answering, and the new one takes the test in the background: the made-up situations,
and the questions that a coordinator picked from the handbook. If it passes, it takes
over. If it doesn't, a coordinator hears why and decides. A service that limits
requests may not get through the test in one go, so it goes on later where it was.

Nothing judges the answers but code, so one model is enough.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sherpa.ai.backup import WithBackup
from sherpa.ai.providers import PROVIDERS, Choice, first_choice, guarded
from sherpa.places import AI, NEXT, use
from sherpa.store import utc_now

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
ANSWERS = "model_trial_answers"  # those of a test that isn't finished
ON_TRIAL = ("waiting", "paused")
TRY_AGAIN = timedelta(hours=1)  # after the service refused to go on
STUCK_AFTER = timedelta(days=2)  # without a single new answer
TOO_OLD = timedelta(days=7)
QUIET = 20.0  # seconds after an answer before the test goes on
LONGEST_PAUSE = 60.0  # however busy it is
MOST_MISSES = 12  # shown to a coordinator


class Stopped(BaseException):  # noqa: N818
    """Sherpa is stopping, so the test goes on next time. Or nobody wants it any more.

    Not an ``Exception``, because those count as a wrong answer of the model.
    """


class Switch:
    """The model that answers people, while a new one may have to prove itself."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        places: Places,
        *,
        now: Callable[[], datetime] = utc_now,
        on_result: Callable[[], None] = lambda: None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._places = places
        self._now = now
        self._on_result = on_result
        self._lock = threading.Lock()
        # A coordinator and the test may both want to change how it stands
        self._deciding = threading.RLock()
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
                    places.allowed(goes_to) and self.trial().get("state") in ON_TRIAL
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

    def use_anyway(self, which: str) -> bool:
        """A coordinator's choice. False if it's not the model in the settings now."""
        if which != _id(self._new):
            return False
        with self._deciding:
            if self.is_kept:
                # In this order, so that a stop in between only means another test
                result = self.trial()
                self.use_new()
                self._store.set(TRIAL, {**result, "state": "chosen"})
        return True

    def test_again(self) -> None:
        """A whole new test, or the rest of one that isn't finished."""
        with self._deciding:
            state = self.trial().get("state")
            if state not in (*ON_TRIAL, "unclear"):
                self._store.set(ANSWERS, {})
            if state != "waiting":
                self._ask_for_test(instead_of=self._old.name if self._old else "")

    def _ask_for_test(self, *, instead_of: str) -> None:
        self._store.set(
            TRIAL,
            {
                "id": _id(self._new),
                "name": self._new.name,
                "state": "waiting",
                "instead_of": instead_of,
                "run": uuid.uuid4().hex,
            },
        )

    # --- Testing ---------------------------------------------------------------

    def look(self, search: Search) -> None:
        """Once a minute: start a test that's waiting, unless one is running."""
        trial = self.trial()
        is_due = trial.get("state") == "waiting" or (
            trial.get("state") == "paused"
            and datetime.fromisoformat(trial["again_at"]) <= self._now()
        )
        if (
            not is_due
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
        before = self.trial()
        try:
            logger.info("Testing %s", self._new.name)
            result = self._test(search, before)
            if result["state"] == "paused":
                result |= self._when_again(before, result)
        except Stopped:
            result = {}
        except Exception:
            logger.exception("The test of %s broke off", self._new.name)
            result = {"state": "unclear", "not_asked": 0, "why": "An error of my own."}
        try:
            if result and self._settle(before, result):
                logger.info("The test of %s: %s", self._new.name, result["state"])
                if result["state"] != "paused" or not before.get("again_at"):
                    self._on_result()  # that it's paused is told once
        except Exception:
            logger.exception("The result for %s isn't saved yet", self._new.name)
        finally:
            self._store.close()  # this thread's own connection

    def _is_wanted(self, test: dict[str, Any]) -> bool:
        """Not once a coordinator has chosen, or asked for a new test."""
        now = self.trial()
        return now.get("run") == test.get("run") and now.get("state") in ON_TRIAL

    def _settle(self, test: dict[str, Any], result: dict[str, Any]) -> bool:
        """Act on a result, unless nobody waits for it any more."""
        with self._deciding:
            if not self._is_wanted(test):
                return False
            if result["state"] == "passed":
                self.use_new()  # first, so that a stop in between means another test
            self._store.set(TRIAL, {**test, **result})
            if result["state"] not in (*ON_TRIAL, "unclear"):
                self._store.set(ANSWERS, {})
            return True

    def _when_again(
        self, before: dict[str, Any], result: dict[str, Any]
    ) -> dict[str, Any]:
        """In an hour, unless nothing has come of it for too long."""
        now = self._now()
        is_further = result["done"] > before.get("done", 0)
        since = now if is_further else _moment(before.get("further_at"), now)
        if now - since >= STUCK_AFTER:
            return {"state": "unclear"}
        return {
            "again_at": (now + TRY_AGAIN).isoformat(),
            "further_at": since.isoformat(),
        }

    def _kept(self) -> dict[str, Any]:
        """Answers of an earlier part of this test. Not if Sherpa asks differently now,
        or if they're old."""
        mark = evals_mark(_id(self._new), self._settings.ai_think)
        saved = self._store.get(ANSWERS, {})
        now = self._now()
        if saved.get("mark") != mark or _moment(saved["from"], now) < now - TOO_OLD:
            saved = {"mark": mark, "from": now.isoformat(), "answers": {}}
            self._store.set(ANSWERS, saved)
        answers: dict[str, Any] = saved["answers"]
        return answers

    def _keep(self, test: dict[str, Any], key: str, answer: Any) -> None:
        with self._deciding:
            if not self._is_wanted(test):
                raise Stopped
            saved = self._store.get(ANSWERS, {})
            saved["answers"][key] = answer
            self._store.set(ANSWERS, saved)

    def _test(self, search: Search, test: dict[str, Any]) -> dict[str, Any]:
        # Imported here, because the evals bring a whole made-up group with them
        from functools import partial

        from sherpa.evals import key_of, load_cases, own, take_test

        setup = self._store.setup()
        pages = list(self._store.texts().values())
        picked = self._store.get(QUESTIONS, [])
        questions = own.still_there(picked, pages)
        score = take_test(
            _Polite(
                guarded(
                    self._new,
                    self._settings,
                    self._places,
                    think=self._settings.ai_think,
                    for_test=True,
                ),
                self,
            ),
            load_cases(),
            own=[
                (
                    key_of([q, self._store.passages_state()]),
                    partial(own.ask, question=q, setup=setup, search=search),
                )
                for q in questions
            ],
            kept=self._kept(),
            keep=partial(self._keep, test),
            parallel=1,
            sleep=self._pause,
            tell=logger.info,
        )
        return summary(score) | {"gone": len(picked) - len(questions)}

    def _pause(self, seconds: float) -> None:
        if self._stopping.wait(seconds):
            raise Stopped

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
    from sherpa.evals.patience import will_pass

    good = score.is_good
    honesty = score.honesty
    asked = len(score.asked) + (honesty.honest if honesty else 0)
    misses = [r for r in score.asked if not r.passed]
    return {
        "state": ("paused" if will_pass(score.refusal) else "unclear")
        if good is None
        else "passed"
        if good
        else "failed",
        "done": asked,
        "of": asked + score.not_asked,
        "kinds": {
            kind: [sum(r.passed for r in group), len(group)]
            for kind, group in score.kinds().items()
        },
        "passed": score.passed,
        "asked": len(score.asked),
        "false_claims": [honesty.caught, honesty.false_claims] if honesty else [],
        "misses": [[r.kind, r.name] for r in misses[:MOST_MISSES]],
        "not_asked": score.not_asked,
        "why": score.why_not_asked if score.not_asked else "",
    }


def evals_mark(model: str, think: str) -> str:
    """Changes when the model is asked in another way, as after an update."""
    import sherpa.agent

    found = hashlib.sha256(f"{model} {think}".encode())
    for path in sorted(Path(sherpa.agent.__file__).parent.rglob("*.py")):
        found.update(path.read_bytes())
    return found.hexdigest()[:16]


def _moment(text: str | None, otherwise: datetime) -> datetime:
    return datetime.fromisoformat(text) if text else otherwise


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
