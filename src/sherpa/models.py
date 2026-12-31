"""The records Sherpa keeps."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datetime import datetime


class PersonState(StrEnum):
    EXISTING = "existing"  # was here before Sherpa, never messaged by it
    WAITING = "waiting"  # joined before setup was finished
    INTAKE = "intake"  # greeted, no plan yet
    ONBOARDING = "onboarding"
    FINISHED = "finished"


class StepAbout(StrEnum):
    """Steps that a tool finishes by itself, and the rest."""

    GENERAL = "general"
    CHANNEL = "channel"
    ORIENTATION = "orientation"


class StepState(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"


@dataclass(frozen=True)
class Person:
    user_id: str
    name: str = ""
    time_zone: str = "UTC"
    state: PersonState = PersonState.EXISTING
    channel_id: str = ""
    role: str = ""
    language: str = ""  # as a word, like "Spanish". Empty means not known
    facts: tuple[str, ...] = ()
    last_heard_at: datetime | None = None
    check_ins: int = 0
    checked_in_at: datetime | None = None
    check_ins_off: bool = False
    joined_at: datetime | None = None
    finished_at: datetime | None = None
    playbook: str = ""  # the one being followed, for so many more messages
    playbook_left: int = 0
    forget_before: datetime | None = None  # nothing older is read back from Slack


@dataclass(frozen=True)
class Step:
    id: int
    title: str
    state: StepState = StepState.PENDING
    note: str = ""
    about: StepAbout = StepAbout.GENERAL


@dataclass(frozen=True)
class Job:
    """One row of the inbox: a message to answer, or something the scheduler asked for."""

    id: int
    key: str
    user_id: str
    kind: str
    payload: dict[str, Any]
    status: str
    tries: int
    reply: str | None


@dataclass(frozen=True)
class Action:
    """One tool call. "started" with no result means the process died in the middle."""

    id: int
    tool: str
    arguments: dict[str, Any]
    changes: bool
    state: str
    result: dict[str, Any] | None


@dataclass(frozen=True)
class Slot:
    """An orientation time a coordinator offers."""

    id: int
    starts_at: datetime
    minutes: int
    place: str
    capacity: int
    booked: int = 0

    @property
    def is_full(self) -> bool:
        return self.booked >= self.capacity


@dataclass(frozen=True)
class Question:
    """A question Sherpa passed to a coordinator."""

    id: int
    user_id: str
    text: str
    created_at: datetime
    answer: str | None = None
    answered_by: str | None = None


@dataclass(frozen=True)
class Reminder:
    id: int
    user_id: str
    text: str
    due_at: datetime


@dataclass(frozen=True)
class Introduction:
    id: int
    user_id: str
    channel_id: str
    text: str
    state: str  # draft, posting, posted, discarded


@dataclass(frozen=True)
class Said:
    """One message from a conversation."""

    role: str  # user or assistant
    text: str
    at: datetime


@dataclass(frozen=True)
class Passage:
    """A piece of something Sherpa has read, found by a search."""

    id: int
    text: str
    title: str
    url: str = ""
    page: int | None = None
    kind: str = "website"
    is_sure: bool = True  # False when it may only be related


@dataclass(frozen=True)
class Playbook:
    """How a coordinator wants something handled, in their own words."""

    id: int
    name: str
    use_when: str
    text: str
    origin: str = "slack"  # or folder


@dataclass(frozen=True)
class Approval:
    """What a coordinator decided about a tool."""

    server: str
    tool: str
    pin: str
    for_everyone: bool = False
    only_looks: bool = False
    is_on: bool = True


@dataclass(frozen=True)
class PluginCall:
    """Something an outside tool was, or would be, asked to do."""

    id: int
    user_id: str
    server: str
    tool: str
    pin: str
    arguments: dict[str, Any]
    state: str  # drafted, waiting, started, done, failed, unknown, dropped
    created_at: datetime
    asked_in: str = ""  # the key of the message with its card


@dataclass(frozen=True)
class Channel:
    id: str
    name: str
    about: str = ""


@dataclass(frozen=True)
class OrganizationSetup:
    """What a coordinator chose in the setup form."""

    organization: str = ""
    website: str = ""
    coordinator_id: str = ""
    channels: tuple[Channel, ...] = ()
    check_ins: bool = True
    weekly_summary: bool = True
    done: bool = False

    def channel(self, name: str) -> Channel | None:
        wanted = name.lstrip("#").casefold()
        return next((c for c in self.channels if c.name.casefold() == wanted), None)


@dataclass(frozen=True)
class PersonProgress:
    person: Person
    steps: tuple[Step, ...] = field(default=())
    booked_at: datetime | None = None

    @property
    def done(self) -> int:
        return sum(1 for s in self.steps if s.state == StepState.DONE)

    @property
    def current(self) -> str:
        return next(
            (s.title for s in self.steps if s.state == StepState.IN_PROGRESS), ""
        )
