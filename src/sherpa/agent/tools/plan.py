"""Create the onboarding plan and work through it."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from sherpa import planning
from sherpa.agent.tools.base import Arguments, Tool, ToolError, Turn
from sherpa.models import PersonState, Step, StepAbout

MAX_FACTS = 20


def save_plan(turn: Turn, steps: list[Step]) -> None:
    """Save the steps, and whether that finishes or reopens onboarding."""
    person = turn.store.person(turn.person.user_id) or turn.person
    turn.store.save_steps(person.user_id, steps)
    if planning.is_finished(steps):
        if person.state != PersonState.FINISHED:
            turn.store.update_person(
                person.user_id, state=PersonState.FINISHED, finished_at=turn.now()
            )
    elif steps:
        turn.store.update_person(
            person.user_id, state=PersonState.ONBOARDING, finished_at=None
        )


def _as_steps(planned: list[PlannedStep]) -> list[Step]:
    return [Step(id=0, title=p.title, about=p.about) for p in planned]


def _merge(known: tuple[str, ...], new: list[str]) -> list[str]:
    """Add facts, without keeping the same one twice in other spellings."""
    facts = {f.casefold().strip(" ."): f for f in [*known, *new] if f.strip()}
    return list(facts.values())[-MAX_FACTS:]


def describe(steps: list[Step]) -> list[dict[str, Any]]:
    return [
        {"id": s.id, "title": s.title, "state": s.state.value}
        | ({"note": s.note} if s.note else {})
        for s in steps
    ]


class PlannedStep(Arguments):
    title: str = Field(max_length=100, description="A few words")
    about: StepAbout = Field(
        default=StepAbout.GENERAL,
        description="'channel' for joining their channel and 'orientation' for booking "
        "orientation, so these are ticked off when they happen. Otherwise 'general'.",
    )


class CreatePlanArguments(Arguments):
    role: str = Field(description="The role or team they're joining, in English")
    language: str = Field(
        default="", description="The language they write in, as an English word"
    )
    steps: list[PlannedStep] = Field(
        description="5 to 8 steps in order, from getting to know the organization to a "
        "short wrap-up"
    )
    facts: list[str] = Field(
        default_factory=list,
        description="Anything else they told you that should shape the plan",
    )


class CreatePlan(Tool):
    name = "create_plan"
    label = "Writing the onboarding plan"
    description = (
        "Save the volunteer's onboarding plan. Call this as soon as you know their "
        "role or team."
    )
    arguments = CreatePlanArguments
    changes = True

    def available(self, turn: Turn) -> bool:
        return turn.is_private and not turn.store.steps(turn.person.user_id)

    def run(self, turn: Turn, arguments: CreatePlanArguments) -> dict[str, Any]:
        if turn.store.steps(turn.person.user_id):
            raise ToolError("They already have a plan")
        try:
            steps = planning.new_plan(_as_steps(arguments.steps))
        except ValueError as e:
            raise ToolError(str(e)) from e
        turn.store.save_steps(turn.person.user_id, steps)
        turn.store.update_person(
            turn.person.user_id,
            state=PersonState.ONBOARDING,
            role=arguments.role.strip(),
            language=arguments.language.strip() or turn.person.language,
            facts=_merge(turn.person.facts, arguments.facts),
        )
        return {"plan": describe(steps)}


class CompleteStepArguments(Arguments):
    step: int = Field(
        description="The step's number. Nearly always the one in progress"
    )
    note: str = Field(
        default="", max_length=200, description="What was covered, in a few words"
    )


class CompleteStep(Tool):
    name = "complete_step"
    label = "Updating the plan"
    description = (
        "Mark a step as done and start the next one. Call it only when the volunteer "
        "has done what the step is about or says they're ready to move on. "
        "join_channel and book_orientation tick their own steps, so don't call this "
        "after them. Do call it for something they did before."
    )
    arguments = CompleteStepArguments
    changes = True

    def available(self, turn: Turn) -> bool:
        steps = turn.store.steps(turn.person.user_id)
        return turn.is_private and bool(steps) and not planning.is_finished(steps)

    def run(self, turn: Turn, arguments: CompleteStepArguments) -> dict[str, Any]:
        user_id = turn.person.user_id
        try:
            steps = planning.complete(
                turn.store.steps(user_id), arguments.step, arguments.note
            )
        except ValueError as e:
            raise ToolError(str(e)) from e
        save_plan(turn, steps)
        return {"plan": describe(steps), "finished": planning.is_finished(steps)}


class ChangePlanArguments(Arguments):
    remaining_steps: list[PlannedStep] = Field(
        description="Every step still to come, in order. Steps that are done or in "
        "progress stay as they are, so leave them out."
    )
    role: str = Field(default="", description="Their new role, if it changed")


class ChangePlan(Tool):
    name = "change_plan"
    label = "Changing the plan"
    description = (
        "Replace the steps that haven't started. Use it when the volunteer's role or "
        "needs change, or they ask to skip, add or reorder steps. After a change of "
        "role, include a step about the new role."
    )
    arguments = ChangePlanArguments
    changes = True

    def available(self, turn: Turn) -> bool:
        return turn.is_private and bool(turn.store.steps(turn.person.user_id))

    def run(self, turn: Turn, arguments: ChangePlanArguments) -> dict[str, Any]:
        user_id = turn.person.user_id
        steps = planning.change_remaining(
            turn.store.steps(user_id), _as_steps(arguments.remaining_steps)
        )
        save_plan(turn, steps)
        if arguments.role.strip():
            turn.store.update_person(user_id, role=arguments.role.strip())
        return {"plan": describe(steps), "finished": planning.is_finished(steps)}


class RememberArguments(Arguments):
    fact: str = Field(max_length=200, description="The fact, in one short sentence")
    replaces: str = Field(
        default="",
        description="The fact in your instructions that this corrects, word for word",
    )


class Remember(Tool):
    name = "remember"
    label = "Making a note"
    description = (
        "Keep something about the volunteer that matters for later, like when they're "
        "free or what they've done before. Don't note their role, plan, bookings or "
        "questions, which are kept already. Never keep health, money, religion, "
        "politics or immigration details."
    )
    arguments = RememberArguments
    changes = True

    def run(self, turn: Turn, arguments: RememberArguments) -> dict[str, Any]:
        person = turn.store.person(turn.person.user_id) or turn.person
        turn.store.update_person(
            person.user_id,
            facts=_merge(
                tuple(f for f in person.facts if f != arguments.replaces),
                [arguments.fact],
            ),
        )
        return {"remembered": arguments.fact}
