"""The test of a model must never blame the model for a service's limits."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import openai
import pytest

from sherpa import evals
from sherpa.agent import claims
from sherpa.ai import Reply
from sherpa.evals.patience import GIVE_UP_AFTER, WAIT, Patient, is_unanswered

if TYPE_CHECKING:
    from pathlib import Path

    from sherpa.ai import Model


def refused(
    message: str = "Too many", *, status: int = 429, after: str = ""
) -> openai.APIStatusError:
    """The error that the real client raises."""
    response = httpx.Response(
        status,
        headers={"retry-after": after} if after else {},
        request=httpx.Request("POST", "https://ai.example.com"),
    )
    return openai.APIStatusError(message, response=response, body=None)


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
    assert sum(clock.slept) == GIVE_UP_AFTER
    asked = model.count
    with pytest.raises(openai.APIStatusError):
        patient.reply([], [])
    assert model.count == asked  # and leaves the service alone after that


def test_a_daily_limit_isnt_worth_waiting_for() -> None:
    clock = Clock()
    patient = clock.around(
        Limited(refused("quotaId: GenerateRequestsPerDayPerProject"))
    )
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
