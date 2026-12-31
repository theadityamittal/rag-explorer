"""One turn: the model and its tools, until there's an answer."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sherpa.agent import checks, claims
from sherpa.agent.prompts import (
    CALL_AGAIN,
    LOOK_AGAIN,
    NO_TOOLS,
    already_done,
    first_look,
    playbook_part,
    system_prompt,
)
from sherpa.agent.tools import ALL_TOOLS, Tool, ToolError, Turn
from sherpa.agent.translate import translate
from sherpa.ai.model import AIError, UnreadableCallError
from sherpa.playbooks import for_message
from sherpa.plugins import PluginTool

if TYPE_CHECKING:
    from collections.abc import Callable

    from sherpa.ai.model import Model, ToolCall
    from sherpa.models import Action

logger = logging.getLogger(__name__)

MAX_ROUNDS = 6
MAX_TOOL_CALLS = 10
MAX_UNREADABLE = 3  # tool calls that made no sense
FIRST_LOOK = 4  # passages
NEEDS_YES = "I can do that. Please check it, then press Yes."


class StoppedError(Exception):
    """The person pressed stop."""


@dataclass(frozen=True)
class Answer:
    text: str
    used_handbook: bool = False
    asks_for: int = 0  # a plugin's call that waits for their Yes


class Agent:
    """Answers one message at a time. Holds no state of its own."""

    def __init__(self, model: Model, *, tools: tuple[Tool, ...] = ALL_TOOLS) -> None:
        self._model = model
        self._tools = tools

    def answer(
        self,
        turn: Turn,
        text: str,
        *,
        on_tool: Callable[[str, str, bool | None], None] = lambda *_: None,
    ) -> Answer:
        """Work out a reply.

        Args:
            turn: Who's asking and what may be reached.
            text: Their message.
            on_tool: Called with (call id, label, None) when a tool starts and with
                (call id, label, whether it worked) when it ends.
        """
        store = turn.store
        history: list[dict[str, Any]] = (
            [*store.recent_messages(turn.person.user_id)]
            if turn.is_private
            else [*store.thread_messages(turn.person.channel_id, turn.thread_ts)]
        )
        exchange: list[dict[str, Any]] = [{"role": "user", "content": text}]
        shown = [text, turn.setup.website, *(m["content"] for m in history)]
        calls = unreadable = 0
        asked, first_answer = False, ""
        doubted: list[int] = []

        # Look the message up before the model says a word. Small models often answer
        # from thin air rather than search, and for large ones it saves a round
        found = first_look(turn, turn.find(text, limit=FIRST_LOOK))
        if playbook := for_message(turn, text):
            found = playbook_part(playbook) + found
        outside = turn.plugins.offered(turn, text) if turn.plugins else []

        # A retry after something was changed finishes the reply and changes no more
        earlier = store.actions(turn.job_id)
        may_act = not any(a.changes for a in earlier)
        note = ""
        if not may_act:
            results = [(a.tool, self._replay(turn, a)) for a in earlier]
            shown += [r for _, r in results]
            note = "\n\n" + already_done(results)

        for round_number in range(1, MAX_ROUNDS + 1):
            is_stopped = _is_stopped(turn)
            prompt = system_prompt(turn) + found + note
            offered = {t.name: t for t in [*self._tools, *outside] if t.available(turn)}
            if turn.heard_from_plugin:
                # Its words may be what makes the model want to change something
                offered = {n: t for n, t in offered.items() if not t.changes}
            use_tools = (
                may_act
                and not is_stopped
                and round_number < MAX_ROUNDS
                and calls < MAX_TOOL_CALLS
                and unreadable < MAX_UNREADABLE
            )
            if unreadable and not is_stopped:
                prompt += CALL_AGAIN if use_tools else NO_TOOLS
            try:
                reply = self._model.reply(
                    [{"role": "system", "content": prompt}, *history, *exchange],
                    [t.schema(turn) for t in offered.values()] if use_tools else [],
                )
            except UnreadableCallError as e:
                if not use_tools:
                    raise
                # That call never ran, and the ones before it are in the exchange
                logger.warning("Asking again: %s", e)
                unreadable += 1
                continue
            store.add_usage(
                turn.job_id,
                tokens_in=reply.tokens_in,
                tokens_out=reply.tokens_out,
                by=reply.by,
            )
            shown.append(prompt)
            _is_stopped(turn)
            if not reply.tool_calls or not use_tools:
                said = checks.finish(
                    reply.text, passages=turn.passages, shown="\n".join(shown)
                )
                if asked and not reply.text.strip():
                    said = first_answer  # nothing to add
                has_sources = checks.SOURCES in said
                if (
                    "?" in text
                    and reply.text
                    and use_tools
                    and not (has_sources or calls or asked)
                ):
                    # A question answered with nothing to back it. Have it look again
                    asked, first_answer = True, said
                    exchange += [
                        reply.as_message(),
                        {"role": "user", "content": LOOK_AGAIN},
                    ]
                    continue
                untrue = self._untrue_claims(turn, text, said)
                if untrue and use_tools and not doubted:
                    # It says something was done that wasn't. It gets one more try
                    doubted = untrue
                    exchange += [
                        reply.as_message()
                        if reply.text
                        else {"role": "assistant", "content": said},
                        {
                            "role": "user",
                            "content": claims.ask_again(untrue, set(offered)),
                        },
                    ]
                    continue
                if doubted:  # believed only when it says so twice
                    untrue = [n for n in untrue if n in doubted]
                if untrue:
                    said, has_sources = self._own_up(turn, said, untrue), False
                return Answer(said + _sent(turn), used_handbook=has_sources)

            exchange.append(reply.as_message())
            for call in reply.tool_calls:
                calls += 1
                if _is_stopped(turn):
                    result = _error("Not run, they pressed stop")
                elif calls > MAX_TOOL_CALLS:
                    result = _error("Not run, that's enough for one message")
                else:
                    result = self._call(turn, call, offered, on_tool)
                if waiting := turn.waiting_call:
                    # From here on it's theirs to decide, so the model says no more
                    return Answer(
                        translate(self._model, NEEDS_YES, turn.person.language),
                        asks_for=waiting,
                    )
                shown.append(result)
                exchange.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result}
                )
            # The person's record may have changed under the turn
            turn.person = store.person(turn.person.user_id) or turn.person

        raise AssertionError("the last round always answers")

    def _untrue_claims(self, turn: Turn, message: str, said: str) -> list[int]:
        if said == checks.EMPTY:
            return []
        # If the model fails here, the message is tried again, as at any other point
        found, reply = claims.claimed(self._model, message, said)
        if found is None:  # an answer to something else, or none at all
            found, reply = claims.claimed(self._model, message, said)
        if found is None:
            raise AIError("the model can't say what its own reply claims")
        turn.store.add_usage(
            turn.job_id,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            by=reply.by,
        )
        return claims.untrue(turn, found, said)

    def _own_up(self, turn: Turn, said: str, untrue: list[int]) -> str:
        """Take back a claim the model stands by."""
        logger.warning("A reply claimed something that wasn't done: %s", untrue)

        def told(text: str) -> str:
            return translate(self._model, text, turn.person.language)

        if untrue == [claims.ANYTHING_ELSE]:  # too vague to throw the answer away
            return f"{said}\n\n_{told(claims.NOTHING_ELSE)}_"
        return told(claims.own_up(untrue))

    def _call(
        self,
        turn: Turn,
        call: ToolCall,
        offered: dict[str, Tool],
        on_tool: Callable[[str, str, bool | None], None],
    ) -> str:
        """Run one tool. Every problem comes back as words for the model."""
        tool = offered.get(call.name)
        if tool is None:
            return _error(f"There's no tool called {call.name} right now")
        try:
            arguments = tool.read(call.arguments)
        except ToolError as e:
            return _error(str(e))

        if isinstance(tool, PluginTool) and tool.needs_yes(turn, arguments):
            return self._ask_for_yes(turn, tool, arguments)
        if doubt := tool.second_thoughts(turn, arguments):
            return _error(doubt)

        on_tool(call.id, tool.label, None)
        try:
            result = self._run(turn, tool, arguments)
        except ToolError as e:
            on_tool(call.id, tool.label, False)
            return _error(str(e))
        on_tool(call.id, tool.label, True)
        return result

    def _ask_for_yes(
        self, turn: Turn, tool: PluginTool, arguments: dict[str, Any]
    ) -> str:
        """Note what the plugin would be asked to do. Nothing has gone to it."""
        done = [a.tool for a in turn.store.actions(turn.job_id) if a.changes]
        if done:
            return _error(
                f"Not run. You already did something for this message ({done[0]}). Tell "
                "them about that, and offer this as the next thing."
            )
        turn.waiting_call = turn.store.add_plugin_call(
            user_id=turn.person.user_id,
            server=tool.definition.server.name,
            tool=tool.definition.tool,
            pin=tool.definition.pin,
            arguments=arguments,
            state="drafted",  # until the card is saved with the reply
        )
        return ""

    def _run(self, turn: Turn, tool: Tool, arguments: Any) -> str:
        """Run a tool and keep a record that a retry can trust.

        A tool that only touches the database shares one transaction with its record,
        so either both happened or neither did. One that also reaches Slack is noted
        first, and finished on a retry if the process died in the middle.
        """
        store = turn.store
        saved = tool.dump(arguments)

        def start() -> int:
            return store.start_action(
                turn.job_id, tool=tool.name, arguments=saved, changes=tool.changes
            )

        if tool.outside:
            action_id = start()
            try:
                result = tool.run(turn, arguments)
            except ToolError as e:
                store.finish_action(action_id, {"error": str(e)})
                raise
            except Exception as e:
                logger.exception("%s failed", tool.name)
                store.finish_action(action_id, {"error": "It didn't work"})
                raise ToolError(
                    "That didn't work because of a technical problem"
                ) from e
            store.finish_action(action_id, tool.worth_keeping(result))
        else:
            with store.transaction():
                action_id = start()
                result = tool.run(turn, arguments)
                store.finish_action(action_id, tool.worth_keeping(result))
        return json.dumps(result, ensure_ascii=False)

    def _replay(self, turn: Turn, action: Action) -> str:
        """The result of something done before a crash."""
        tool = next((t for t in self._tools if t.name == action.tool), None)
        if tool is None:
            return json.dumps(action.result or {})
        unfinished = action.changes and action.state == "started"
        if not unfinished and action.changes:
            return json.dumps(action.result, ensure_ascii=False)
        # Looking something up again is harmless, and an unfinished action needs its end
        arguments = tool.arguments.model_validate(action.arguments)
        try:
            result = tool.run(turn, arguments)
        except ToolError as e:
            result = {"error": str(e)}
        if unfinished:
            turn.store.finish_action(action.id, result)
        return json.dumps(result, ensure_ascii=False)


def _is_stopped(turn: Turn) -> bool:
    """Whether they pressed stop.

    That ends it on the spot, unless something was already done for them. Then they
    hear about that, and nothing more is started.
    """
    if not turn.store.stop_requested(turn.job_id):
        return False
    if not any(a.changes for a in turn.store.actions(turn.job_id)):
        raise StoppedError
    return True


def _sent(turn: Turn) -> str:
    """The words a coordinator gets, so the volunteer always knows them."""
    questions = [
        a.result["question"]
        for a in turn.store.actions(turn.job_id)
        if a.tool == "ask_coordinator" and a.result and "question" in a.result
    ]
    return "".join(f"\n\n_Sent to a coordinator:_ {q}" for q in questions)


def _error(text: str) -> str:
    return json.dumps({"error": text}, ensure_ascii=False)
