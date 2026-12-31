"""What a tool is.

To add one: write a class like the ones in this folder, add it to ``ALL_TOOLS`` in
``__init__.py``, and give it a case in ``evals/cases.json`` that shows when the model
should pick it. If it needs a new Slack permission, add that to ``manifest.json``.

Arguments are a pydantic model, so the schema the model sees and the check on what
it sends back are the same thing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from sherpa.models import OrganizationSetup, Passage, Person
    from sherpa.plugins import Plugins
    from sherpa.search import Search
    from sherpa.slack.client import Slack
    from sherpa.store import Store


class Arguments(BaseModel):
    """Base for a tool's arguments. Unknown ones are refused, so mistakes show."""

    model_config = ConfigDict(extra="forbid")


class NoArguments(Arguments):
    pass


class ToolError(Exception):
    """The tool couldn't do it. The model gets the message and can try another way."""


@dataclass
class Turn:
    """One message being answered, and what tools may reach while answering it.

    A tool gets the person asking from here, never from the model, so the model
    can't act for or read about somebody else.
    """

    job_id: int
    person: Person
    setup: OrganizationSetup
    store: Store
    slack: Slack
    now: Callable[[], datetime]
    search: Search
    thread_ts: str = ""
    is_private: bool = True  # a direct message, not a channel
    is_coordinator: bool = False
    passages: dict[int, Passage] = field(default_factory=dict)
    plugins: Plugins | None = None
    heard_from_plugin: bool = False  # another program's words are in the conversation
    waiting_call: int = 0  # a plugin's call that needs their Yes
    warned: set[str] = field(default_factory=set)  # tools that sent the model back

    def find(self, query: str, limit: int = 6) -> list[Passage]:
        """Look in what Sherpa has read."""
        return self.search.find(query, limit)

    def cite(self, passage: Passage) -> int:
        """Give a passage a number the model can point to."""
        for number, known in self.passages.items():
            if known.id == passage.id:
                return number
        number = len(self.passages) + 1
        self.passages[number] = passage
        return number


class Tool(ABC):
    """One thing the agent can do."""

    name: str
    description: str
    label: str  # shown in Slack while it runs
    arguments: ClassVar[type[Arguments]] = NoArguments

    changes: bool = False
    """It does something, so a retry must not do it again."""

    outside: bool = False
    """It also reaches something outside the database, like Slack. So it runs outside a
    transaction, and must be safe to repeat for the same turn, because a crash can
    leave it half done."""

    def available(self, turn: Turn) -> bool:
        """Whether the model is offered this tool on this turn."""
        return turn.is_private

    def schema(self, turn: Turn) -> dict[str, Any]:  # noqa: ARG002
        """The tool in the chat completions format."""
        full = self.arguments.model_json_schema()
        full.pop("description", None)
        parameters = basic_schema(full)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def read(self, raw: str) -> Any:
        """What the model sent, checked. Raise ToolError if it can't be used."""
        try:
            return self.arguments.model_validate_json(raw or "{}")
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(x) for x in p['loc'])}: {p['msg']}" for p in e.errors()
            )
            raise ToolError(f"Those arguments don't work: {problems}") from e

    def dump(self, arguments: Any) -> dict[str, Any]:
        """The arguments in a form that can be saved."""
        saved: dict[str, Any] = arguments.model_dump(mode="json")
        return saved

    def worth_keeping(self, result: dict[str, Any]) -> dict[str, Any]:
        """The part of a result that's saved with the record of what was done."""
        return result

    def second_thoughts(self, turn: Turn, arguments: Any) -> str:  # noqa: ARG002
        """Why this shouldn't run as it is, in words for the model. Empty if it may."""
        return ""

    @abstractmethod
    def run(self, turn: Turn, arguments: Any) -> dict[str, Any]:
        """Do it and say what happened. Raise ToolError if it can't be done."""


_NOT_EVERYWHERE = ("$defs", "title", "additionalProperties", "default", "format")


def basic_schema(full: dict[str, Any]) -> Any:
    return _plain(full, full.get("$defs", {}))


def _plain(schema: Any, shared: dict[str, Any]) -> Any:
    """The schema with nothing but the basics, which every service understands.

    Some refuse a request over a keyword they don't know. Nothing is lost: arguments
    are checked against the full schema when they come back.
    """
    if isinstance(schema, list):
        return [_plain(s, shared) for s in schema]
    if not isinstance(schema, dict):
        return schema
    if ref := schema.get("$ref"):
        schema = {**shared[ref.rsplit("/", 1)[-1]], **schema}
        del schema["$ref"]
    return {
        k: {name: _plain(prop, shared) for name, prop in v.items()}
        if k == "properties"
        else _plain(v, shared)
        for k, v in schema.items()
        if k not in _NOT_EVERYWHERE
    }
