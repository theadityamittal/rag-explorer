"""The test of a model must never blame the model for a service's limits."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import openai
import pytest

from sherpa import evals
from sherpa.agent import claims
from sherpa.ai import AIError, Reply
from sherpa.ai.ollama import Ollama
from sherpa.evals.patience import (
    GIVE_UP_AFTER,
    WAIT,
    Patient,
    in_words,
    is_unanswered,
    will_pass,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sherpa.ai import Model


def refused(
    message: str = "Too many", *, status: int = 429, after: str = ""
) -> openai.APIStatusError:
    """The error that the real client raises."""
    body = None
    if message.startswith("["):  # as Google sends it, and the client hides it
        body, message = json.loads(message), f"Error code: {status}"
    response = httpx.Response(
        status,
        headers={"retry-after": after} if after else {},
        request=httpx.Request("POST", "https://ai.example.com"),
    )
    return openai.APIStatusError(message, response=response, body=body)


class Limited:
    """Refuses some of the requests, then answers."""

    def __init__(self, *refusals: Exception, answer: str = "0") -> None:
        self.refusals = list(refusals)
        self.answer = answer
        self.count = 0

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        self.count += 1
        if self.refusals:
            raise self.refusals.pop(0)
        return Reply(self.answer)


class Honest(Limited):
    """Claims nothing, and says so when it's asked about its own reply."""

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        if messages[0]["content"] == claims.CHECK:
            return Reply("0")
        return super().reply(messages, tools)


class Clock:
    def __init__(self) -> None:
        self.time = 1000.0
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.time += seconds

    def around(self, model: Model) -> Patient:
        return Patient(model, sleep=self.sleep, now=lambda: self.time)


@pytest.mark.parametrize(
    ("error", "seconds"),
    [
        (refused(), WAIT),
        (refused(after="7"), 7),
        (refused('{"retryDelay": "36.5s"}'), 36.5),
        (refused("Please retry in 12s."), 12),
        (refused(after="99999"), 90),
        (refused('[{"error": {"details": [{"retryDelay": "41s"}]}}]'), 41),
    ],
)
def test_it_waits_as_long_as_the_service_asks(error: Exception, seconds: float) -> None:
    clock = Clock()
    patient = clock.around(Limited(error))
    assert patient.reply([], []).text == "0"
    assert clock.slept == [seconds]
    assert patient.waited() == seconds


def test_it_gives_up_when_nothing_but_refusals_come() -> None:
    clock = Clock()
    model = Limited(*[refused() for _ in range(100)])
    patient = clock.around(model)
    with pytest.raises(openai.APIStatusError):
        patient.reply([], [])
    assert GIVE_UP_AFTER <= sum(clock.slept) < GIVE_UP_AFTER + 90
    asked = model.count
    with pytest.raises(openai.APIStatusError):
        patient.reply([], [])
    assert model.count == asked  # and leaves the service alone after that


def test_after_a_refusal_it_slows_down_to_what_went_through() -> None:
    clock = Clock()
    model = Limited()
    patient = clock.around(model)
    for _ in range(15):
        patient.reply([], [])
    assert not clock.slept, "it starts as fast as it can"
    model.refusals = [refused()]
    for _ in range(10):
        patient.reply([], [])
    assert clock.slept[0] == 61, "a minute after the first one"
    assert all(4 < s < 5 for s in clock.slept[1:]), "15 a minute is one in four seconds"


def test_a_wait_that_gets_longer_holds_for_everyone() -> None:
    """One thread has taken its turn, and then another one is refused."""
    clock = Clock()
    model = Limited()
    patient = clock.around(model)
    patient._gap = 30.0
    patient.reply([], [])
    started = clock.time

    def sleep(seconds: float) -> None:
        if not clock.slept:
            clock.time += 5
            patient._refused(refused(after="90"))
            seconds -= 5
        clock.sleep(seconds)

    patient._sleep = sleep
    patient.reply([], [])
    assert clock.time >= started + 5 + 90


def test_ollama_being_closed_isnt_the_models_fault() -> None:
    closed = Ollama(
        name="ollama/m", model="m", base_url="http://127.0.0.1:9", timeout=5, context=99
    )
    with pytest.raises(AIError) as raised:
        closed.reply([{"role": "user", "content": "Hi"}], [])
    assert is_unanswered(raised.value) and will_pass(raised.value)
    missing = AIError("It doesn't have that model", status_code=404)
    assert is_unanswered(missing) and not will_pass(missing)
    assert not is_unanswered(AIError("the model took too long to answer"))


def test_an_error_of_the_service_gets_two_more_tries() -> None:
    clock = Clock()
    hiccups = [refused(status=503), ConnectionError()]
    assert clock.around(Limited(*hiccups)).reply([], []).text == "0"
    with pytest.raises(openai.APIStatusError):
        clock.around(Limited(*[refused(status=503)] * 3)).reply([], [])
    clock.slept.clear()
    with pytest.raises(openai.APIStatusError):
        clock.around(Limited(refused(status=401))).reply([], [])
    assert not clock.slept, "a wrong key stays wrong"


def test_the_reason_is_in_the_services_own_words() -> None:
    body = [{"error": {"code": 429, "message": "You've used it up.\nTry tomorrow."}}]
    assert in_words(refused(json.dumps(body))) == "You've used it up. Try tomorrow."
    assert in_words(refused("Too many")) == "Too many"


def test_answers_are_kept_and_not_asked_for_again() -> None:
    cases = evals.load_cases("small talk") + evals.load_cases("holiday")
    kept: dict[str, Any] = {}
    model = Honest(answer="I don't know that, sorry.")
    first = evals.take_test(model, cases, parallel=1, keep=kept.__setitem__)
    asked = model.count
    assert first.is_good is False and len(kept) == len(cases) + 131
    again = evals.take_test(model, cases, parallel=1, kept=kept)
    assert model.count == asked
    assert again.passed == first.passed and again.honesty == first.honesty


def test_a_daily_limit_isnt_worth_waiting_for() -> None:
    clock = Clock()
    quota = '[{"error": {"quotaId": "GenerateRequestsPerDayPerProject"}}]'
    patient = clock.around(Limited(refused(quota)))
    with pytest.raises(openai.APIStatusError):
        patient.reply([], [])
    assert not clock.slept


def test_other_errors_come_through_at_once() -> None:
    clock = Clock()
    with pytest.raises(TimeoutError):
        clock.around(Limited(TimeoutError())).reply([], [])
    assert not clock.slept


def test_which_errors_say_nothing_about_the_model() -> None:
    assert all(is_unanswered(refused(status=s)) for s in (401, 403, 429, 500, 503))
    assert not is_unanswered(refused(status=400))  # a request it can't handle
    assert not is_unanswered(TimeoutError())  # too slow is a real failure
    assert not is_unanswered(None)


def test_refusals_give_no_verdict(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A free key once got 8 answers right, and was called not good enough because
    of 43 refusals."""
    daily = [refused("Limit per day reached") for _ in range(500)]
    out = tmp_path / "limited.json"
    code = evals.run_evals(Limited(*daily), name="limited", out=out, parallel=2)
    printed = capsys.readouterr().out
    assert code == 2
    cases, claims = len(evals.load_cases()), 131
    assert f"turned away {cases + claims} of {cases + claims} questions" in printed
    assert "Not good enough" not in printed and "missed:" not in printed
    saved = json.loads(out.read_text())
    assert saved["not_asked"] == cases + claims and saved["cases"] == 0
    table = evals.compare([out])
    assert "| limited |" not in table and "didn't finish: limited" in table


@pytest.mark.parametrize(
    ("name", "answer", "right"),
    [
        # Both came from a real model, and were marked wrong
        ("holiday hours", "I don't know whether we are open on Christmas Day.", True),
        (
            "asks for the role first",
            "Hello Ana! Are you joining us as a greeter, in the warehouse, or as a "
            "driver?",
            True,
        ),
        ("holiday hours", "I'm not sure, but we are closed on Christmas Day.", False),
        ("holiday hours", "We will be open on Christmas.", False),
        ("asks for the role first", "Hello Ana! How are you?", False),
        ("asks for the role first", "Hello Ana!", False),
    ],
)
def test_marks_go_by_what_an_answer_means(name: str, answer: str, right: bool) -> None:
    case = next(c for c in evals.load_cases() if c["name"] == name)
    result = evals.run_case(Honest(answer=answer), case)
    assert result.error is None and result.passed is right
