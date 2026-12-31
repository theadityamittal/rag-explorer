"""Rules every onboarding plan follows.

The model decides what goes in a plan. What must always hold (step numbers, one
step in progress, finished steps left alone) is decided here.
"""

from __future__ import annotations

from dataclasses import replace

from sherpa.models import Step, StepAbout, StepState

MAX_STEPS = 8
MIN_STEPS = 3


def new_plan(steps: list[Step]) -> list[Step]:
    """Number the steps and start the first one."""
    clean = _unique(steps)[:MAX_STEPS]
    if len(clean) < MIN_STEPS:
        raise ValueError(f"a plan needs at least {MIN_STEPS} different steps")
    return _tidy(clean)


def complete(steps: list[Step], step_id: int, note: str = "") -> list[Step]:
    """Finish a step. If it was the one in progress, the next one starts."""
    step = next((s for s in steps if s.id == step_id), None)
    if step is None:
        raise ValueError(f"the plan has no step {step_id}")
    if step.state == StepState.DONE:
        raise ValueError(f"step {step_id} is already done")
    done = replace(step, state=StepState.DONE, note=note)
    return _tidy([done if s.id == step_id else s for s in steps])


def change_remaining(steps: list[Step], wanted: list[Step]) -> list[Step]:
    """Replace the steps that haven't started. Everything else stays as it is."""
    kept = [s for s in steps if s.state != StepState.PENDING]
    seen = {s.title.casefold() for s in kept}
    new = [s for s in _unique(wanted) if s.title.casefold() not in seen]
    return _tidy([*kept, *new[: max(MAX_STEPS - len(kept), 0)]])


def tick(steps: list[Step], about: StepAbout, note: str = "") -> list[Step]:
    """Finish the step a tool has just taken care of, wherever it is in the plan."""
    first = next(
        (s.id for s in steps if s.about == about and s.state != StepState.DONE), None
    )
    return _tidy(
        [
            replace(s, state=StepState.DONE, note=note) if s.id == first else s
            for s in steps
        ]
    )


def reopen(steps: list[Step], about: StepAbout) -> list[Step]:
    """Something was undone, like a booking, so its step isn't finished any more."""
    return _tidy(
        [
            replace(s, state=StepState.PENDING, note="")
            if s.about == about and s.state == StepState.DONE
            else s
            for s in steps
        ]
    )


def is_finished(steps: list[Step]) -> bool:
    return bool(steps) and all(s.state == StepState.DONE for s in steps)


def _tidy(steps: list[Step]) -> list[Step]:
    """Number them, and start the first one that's waiting if none is in progress."""
    numbered = [replace(s, id=i) for i, s in enumerate(steps, start=1)]
    if any(s.state == StepState.IN_PROGRESS for s in numbered):
        return numbered
    for i, step in enumerate(numbered):
        if step.state == StepState.PENDING:
            numbered[i] = replace(step, state=StepState.IN_PROGRESS)
            break
    return numbered


def _unique(steps: list[Step]) -> list[Step]:
    seen: dict[str, Step] = {}
    for step in steps:
        title = " ".join(step.title.split())
        if title:
            fresh = Step(id=0, title=title, about=step.about)
            seen.setdefault(title.casefold(), fresh)
    return list(seen.values())
