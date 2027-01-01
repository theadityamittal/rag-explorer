"""The AI layer: every provider's own format, and what happens when one fails."""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from sherpa.agent.tools import ALL_TOOLS, Tool
from sherpa.ai import AIError, Reply, ToolCall, ai_model, backup_choice, first_choice
from sherpa.ai.backup import REST, WithBackup
from sherpa.ai.model import UnreadableCallError, for_model, without_thinking
from sherpa.evals import load_cases, run_case
from sherpa.settings import Settings
from tests.simulator.ai import AISimulator, call, rules, say
from tests.simulator.world import COORDINATOR, World, elsewhere

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

TOOL = {
    "type": "function",
    "function": {
        "name": "look_up",
        "description": "Look something up",
        "parameters": {"type": "object", "properties": {"word": {"type": "string"}}},
    },
}


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


# --- Choosing one --------------------------------------------------------------


def test_without_settings_it_is_ollama_on_this_computer() -> None:
    choice = first_choice(settings())
    assert choice.provider == "ollama" and choice.goes_to == "this computer"
    assert choice.base_url == "http://localhost:11434"
    assert backup_choice(settings()) is None


@pytest.mark.parametrize(
    ("values", "problem"),
    [
        ({"ai_provider": "gemmini"}, "AI_PROVIDER must be one of: ollama, gemini"),
        ({"ai_provider": "gemini"}, "AI_API_KEY is missing"),
        ({"ai_provider": "openai", "ai_api_key": "k"}, "AI_MODEL is missing"),
        ({"ai_provider": "compatible", "ai_model": "m"}, "AI_BASE_URL is missing"),
        ({"backup_ai_provider": "gemini"}, "BACKUP_AI_API_KEY is missing"),
        (
            {"ai_provider": "gemini", "ai_api_key": "k", "ai_base_url": "http://x"},
            "Remove AI_BASE_URL: gemini has its own address",
        ),
    ],
)
def test_a_wrong_setting_says_what_to_fix(values: dict[str, str], problem: str) -> None:
    with pytest.raises(AIError, match=problem):
        ai_model(settings(**values))


def test_it_says_where_messages_really_go() -> None:
    def goes_to(**values: Any) -> str:
        return first_choice(settings(**values)).goes_to

    assert goes_to(ollama_url="http://host.docker.internal:11434") == "this computer"
    assert goes_to(ai_base_url="https://ollama.com") == "ollama.com"
    assert goes_to(ai_provider="gemini", ai_api_key="k") == "Google"


def test_tools_use_only_what_every_service_understands() -> None:
    """Some services refuse a request over a schema keyword they don't know."""
    known = {"type", "properties", "required", "description", "enum", "items"}
    known |= {"minLength", "maxLength"}

    def check(schema: dict[str, Any]) -> None:
        assert set(schema) <= known, schema
        for prop in schema.get("properties", {}).values():
            check(prop)
        if "items" in schema:
            check(schema["items"])

    for tool in ALL_TOOLS:
        parameters = Tool.schema(tool, None)["function"]["parameters"]  # type: ignore[arg-type]
        assert parameters["type"] == "object"
        check(parameters)


# --- Ollama --------------------------------------------------------------------


class OllamaSimulator:
    """Ollama's own API, as strict about its format as the real one or stricter."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.answers: list[tuple[int, dict[str, Any]]] = []
        simulator = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None: ...

            def do_POST(self) -> None:
                size = int(self.headers["Content-Length"])
                request = json.loads(self.rfile.read(size))
                simulator.requests.append(request)
                for m in request["messages"]:
                    assert isinstance(m["content"], str)
                    for c in m.get("tool_calls", []):
                        assert isinstance(c["function"]["arguments"], dict)
                    assert m["role"] != "tool" or m["tool_name"]
                status, answer = simulator.answers.pop(0)
                body = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def ollama() -> Iterator[OllamaSimulator]:
    simulator = OllamaSimulator()
    yield simulator
    simulator.server.shutdown()
    simulator.server.server_close()


def test_ollama_uses_tools_and_makes_room(ollama: OllamaSimulator) -> None:
    ollama.answers = [
        (
            200,
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": "Hm",
                    "tool_calls": [
                        {"function": {"name": "look_up", "arguments": {"word": "é"}}}
                    ],
                },
                "prompt_eval_count": 30,
                "eval_count": 5,
            },
        ),
        (200, {"message": {"role": "assistant", "content": "Found it."}}),
    ]
    model = ai_model(settings(ai_base_url=f"{ollama.url}/v1/", ai_think="off"))
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Look up é"}]
    first = model.reply(messages, [TOOL])
    assert first.tool_calls[0].name == "look_up"
    assert json.loads(first.tool_calls[0].arguments) == {"word": "é"}
    assert (first.tokens_in, first.tokens_out) == (30, 5)

    messages += [
        first.as_message(),
        {"role": "tool", "tool_call_id": first.tool_calls[0].id, "content": "{}"},
    ]
    assert model.reply(messages, [TOOL]).text == "Found it."
    sent = ollama.requests[-1]
    assert sent["options"] == {"num_ctx": 16_384}
    assert sent["truncate"] is False and sent["think"] is False
    assert sent["messages"][-1] == {
        "role": "tool",
        "tool_name": "look_up",
        "content": "{}",
    }


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ("<think>Hm, parking.</think>Behind the library.", "Behind the library."),
        ("Behind it.</think>\n\nBehind the library.", "Behind the library."),
        ("Behind the library.</think>", "Behind the library."),
        ("Behind the library.<think>Was that right", "Behind the library."),
        ("<Thinking>\nHm\n</Thinking>\nYes.", "Yes."),
        ("<think>only thoughts", ""),
        ("I think </b> is a tag.", "I think </b> is a tag."),
    ],
)
def test_thinking_stays_out_of_replies(written: str, meant: str) -> None:
    assert without_thinking(written) == meant


@pytest.mark.parametrize(
    "problem",
    [
        "invalid Inkling2 tool call: invalid character ':' after array element",
        "error parsing tool call: raw='{', err=unexpected end of JSON input",
    ],
)
def test_an_unreadable_tool_call_can_be_asked_again(
    ollama: OllamaSimulator, problem: str
) -> None:
    model = ai_model(settings(ai_base_url=ollama.url, ai_model="inkling"))
    ollama.answers = [(500, {"error": problem}), (400, {"error": "no tool support"})]
    with pytest.raises(UnreadableCallError):
        model.reply([{"role": "user", "content": "Hi"}], [TOOL])
    with pytest.raises(AIError) as other:
        model.reply([{"role": "user", "content": "Hi"}], [TOOL])
    assert not isinstance(other.value, UnreadableCallError)


def test_the_backup_is_left_alone_over_an_unreadable_call() -> None:
    class Clumsy:
        def reply(self, *_: object) -> Reply:
            raise UnreadableCallError("?")

    class Backup:
        def reply(self, *_: object) -> Reply:
            raise AssertionError("not needed")

    with pytest.raises(UnreadableCallError):
        WithBackup(Clumsy(), Backup(), is_allowed=lambda: True).reply([], [])


def test_ollama_problems_are_explained(ollama: OllamaSimulator) -> None:
    model = ai_model(settings(ai_base_url=ollama.url, ai_model="qwen"))
    ollama.answers = [
        (404, {"error": "model 'qwen' not found"}),
        (400, {"error": "the input length exceeds the context length"}),
    ]
    hello = [{"role": "user", "content": "Hi"}]
    with pytest.raises(AIError, match="ollama pull qwen"):
        model.reply(hello, [])
    with pytest.raises(AIError, match="exceeds the context length"):
        model.reply(hello, [])
    # An Ollama too old to refuse a long prompt says how much it kept
    ollama.answers = [
        (200, {"message": {"content": "Hi"}, "prompt_eval_count": 16_384}),
    ]
    with pytest.raises(AIError, match="didn't fit"):
        model.reply(hello, [])
    closed = ai_model(settings(ai_base_url="http://127.0.0.1:9"))
    with pytest.raises(AIError, match="Is it installed and open"):
        closed.reply(hello, [])


# --- LiteLLM -------------------------------------------------------------------


def test_litellm_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)  # as if it isn't installed
    with pytest.raises(AIError, match=r"requirements/litellm\.txt"):
        ai_model(settings(ai_provider="litellm", ai_model="mistral/small"))


def test_litellm_gets_the_same_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a stand-in for the library, which speaks OpenAI's format."""
    from openai.types.chat import ChatCompletion

    asked: list[dict[str, Any]] = []

    def completion(**request: Any) -> ChatCompletion:
        asked.append(request)
        message = call(("look_up", {"word": "x"}))
        return ChatCompletion.model_validate(
            {
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {"index": 0, "finish_reason": "tool_calls", "message": message}
                ],
            }
        )

    library = types.ModuleType("litellm")
    library.completion = completion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", library)
    model = ai_model(
        settings(ai_provider="litellm", ai_model="mistral/small", ai_api_key="k")
    )
    reply = model.reply([{"role": "user", "content": "x"}], [TOOL])
    assert reply.tool_calls[0].name == "look_up"
    assert asked[0]["model"] == "mistral/small" and asked[0]["tools"] == [TOOL]


def test_the_real_litellm() -> None:
    """Runs where the library is installed. CI has a job for that."""
    pytest.importorskip("litellm")
    service = AISimulator(rules)
    model = ai_model(
        settings(
            ai_provider="litellm",
            ai_model="openai/simulated",
            ai_base_url=service.url,
            ai_api_key="simulated",
        )
    )
    case = next(c for c in load_cases() if c["name"] == "asks a person when told to")
    result = run_case(model, {**case, "say": "Ask a person: is there a ramp?"})
    service.close()
    assert "ask_coordinator" in result.tools and not result.error
    assert len(service.requests) >= 2 and not service.complaints


# --- The backup ----------------------------------------------------------------


class Fixed:
    def __init__(self, name: str, *, fails: bool = False) -> None:
        self.name = name
        self.fails = fails
        self.seen: list[list[dict[str, Any]]] = []

    def reply(self, messages: list[dict[str, Any]], _: list[dict[str, Any]]) -> Reply:
        self.seen.append(for_model(messages, self.name))
        if self.fails:
            raise TimeoutError("down")
        return Reply("Hello", by=self.name)


def test_the_backup_waits_for_permission() -> None:
    first, backup = Fixed("first", fails=True), Fixed("backup")
    allowed = False
    both = WithBackup(first, backup, is_allowed=lambda: allowed)
    with pytest.raises(TimeoutError):
        both.reply([], [])
    assert not backup.seen
    allowed = True
    assert both.reply([], []).by == "backup"


def test_whether_the_backup_may_step_in_is_asked_when_its_needed() -> None:
    allowed = True

    class Slow:
        def reply(self, *_: Any) -> Reply:
            nonlocal allowed
            allowed = False  # a coordinator says no, or the new model fails its test
            raise TimeoutError

    backup = Fixed("backup")
    with pytest.raises(TimeoutError):
        WithBackup(Slow(), backup, is_allowed=lambda: allowed).reply([], [])
    assert not backup.seen


def test_the_first_one_rests_and_gets_another_chance() -> None:
    first, backup = Fixed("first", fails=True), Fixed("backup")
    clock = [1000.0]
    both = WithBackup(first, backup, is_allowed=lambda: True, now=lambda: clock[0])
    both.reply([], [])
    both.reply([], [])
    assert len(first.seen) == 1 and len(backup.seen) == 2
    first.fails = False
    clock[0] += REST + 1
    assert both.reply([], []).by == "first"


def test_a_conversation_can_change_hands_halfway() -> None:
    """Ids and signatures of one service would make the next refuse the request."""
    calls = (ToolCall("a", "look_up", '{"word": "x"}'), ToolCall("b", "book", "{}"))
    raw = {"role": "assistant", "content": None, "signature": "s", "tool_calls": []}
    messages = [
        {"role": "system", "content": "Rules"},
        {"role": "user", "content": "Do both"},
        Reply(tool_calls=calls, by="first", raw=raw).as_message(),
        {"role": "tool", "tool_call_id": "a", "content": "found"},
        {"role": "tool", "tool_call_id": "b", "content": "booked"},
    ]
    assert for_model(messages, "first")[2] == raw
    retold = for_model(messages, "backup")
    assert [m["role"] for m in retold] == ["system", "user"]
    said = retold[1]["content"]
    assert said.startswith("Do both\n\n(Done so far")
    assert '- look_up {"word": "x"}: found\n- book {}: booked' in said
    assert messages[1]["content"] == "Do both"  # the original is untouched


# --- In the whole application --------------------------------------------------


@pytest.fixture
def cloud() -> Iterator[AISimulator]:
    simulator = AISimulator(lambda _: say("Hello from the backup."))
    yield simulator
    simulator.close()


def test_a_coordinator_decides_whether_messages_leave(
    tmp_path: Path, cloud: AISimulator
) -> None:
    with World(
        tmp_path,
        backup_ai_provider="compatible",
        backup_ai_model="cloudy",
        backup_ai_base_url=elsewhere(cloud),
    ) as world:
        _backup_scene(world, cloud)


def _backup_scene(world: World, cloud: AISimulator) -> None:
    world.set_up()
    home = str(world.slack.open_home(COORDINATOR))
    assert "cloudy, off until you allow 127.1" in home
    world.pass_time(minutes=1)
    asked = world.slack.seen_by(COORDINATOR)[-1]
    assert "127.1 would now get" in str(asked.blocks)
    assert "I carry on without it" in str(asked.blocks)

    world.ai.fail(*["500"] * 30)
    world.slack.join("UANA", "Ana")
    world.settle()
    assert "something went wrong" in world.ask("UANA", "Hello there").text
    assert not cloud.requests

    world.slack.press(COORDINATOR, "allow_place")
    world.settle()
    assert "off until" not in str(world.slack.open_home(COORDINATOR))
    world.ai.fail(*["500"] * 30)
    assert "Hello from the backup." in world.ask("UANA", "Hello again").text
    assert world.sherpa.store.recent_jobs(1)[0]["answered_by"] == "compatible/cloudy"
    world.ai.faults.clear()
