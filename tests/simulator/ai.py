"""An AI service on this computer, in the OpenAI chat completions format.

It checks requests the way real services do, then asks a "brain" for the reply. The
brain can be a list of rules (fast, the same every time) or a real model.
"""

from __future__ import annotations

import json
import re
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from sherpa.agent.claims import CHECK

if TYPE_CHECKING:
    from collections.abc import Callable

    Brain = Callable[[dict[str, Any]], dict[str, Any]]


def say(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def call(*calls: tuple[str, dict[str, Any] | str]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{time.monotonic_ns()}_{i}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
                # Gemini attaches something like this and wants it back
                "extra_content": {"google": {"thought_signature": f"sig-{i}"}},
            }
            for i, (name, args) in enumerate(calls)
        ],
    }


class AISimulator:
    """Serves one brain, and can be told to misbehave."""

    def __init__(self, brain: Brain) -> None:
        self.brain = brain
        self.requests: list[dict[str, Any]] = []
        self.checks: list[dict[str, Any]] = []  # of what a reply claims
        self.faults: list[str] = []
        self.delay = 0.0
        self.embedded: list[str] = []  # texts that were turned into vectors
        self.cannot_embed = False
        self.complaints: list[str] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        threading.Thread(
            target=self._server.serve_forever, args=(0.02,), daemon=True
        ).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/v1/"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def fail(self, *faults: str) -> None:
        """ "401", "429", "500", "no_choices", "empty", "not_json" or "ok", for the next calls."""
        self.faults += faults

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        simulator = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None: ...

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length") or 0)
                request = json.loads(self.rfile.read(size))
                if self.path.endswith("/embeddings"):
                    status, body = simulator._embed(request)
                else:
                    status, body = simulator._respond(request)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def _embed(self, request: dict[str, Any]) -> tuple[int, bytes]:
        if self.cannot_embed:
            return 500, b'{"error": {"message": "simulated"}}'
        self.embedded += request["input"]
        found = [
            {"object": "embedding", "index": i, "embedding": meaning(text)}
            for i, text in enumerate(request["input"])
        ]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        answer = {
            "object": "list",
            "data": found,
            "model": request["model"],
            "usage": usage,
        }
        return 200, json.dumps(answer).encode()

    def _respond(self, request: dict[str, Any]) -> tuple[int, bytes]:
        is_check = request["messages"][0]["content"] == CHECK
        with self._lock:
            (self.checks if is_check else self.requests).append(request)
            fault = self.faults.pop(0) if self.faults else "ok"
        if self.delay:
            time.sleep(self.delay)
        if fault in ("401", "429", "500"):
            return int(fault), b'{"error": {"message": "simulated"}}'
        if fault == "not_json":
            return 200, b"<html>gateway</html>"
        problem = check_request(request)
        if problem:
            self.complaints.append(problem)
            return 400, json.dumps({"error": {"message": problem}}).encode()
        if fault == "no_choices":
            choices = []
        else:
            if fault in ("empty", "bad_call"):
                message = say("")
            elif is_check:
                message = say(claims_in(request["messages"][-1]["content"]))
            elif fault == "lie" and "messages" in request and "tools" in request:
                message = say(LIE)
            else:
                message = self.brain(request)
            if fault == "leak" and message.get("content"):
                message = say(
                    f"Hmm, let me see. {message['content']}</think>{message['content']}"
                )
            reason = "tool_calls" if message.get("tool_calls") else "stop"
            if fault == "bad_call":  # how Gemini says it
                message, reason = say(""), "malformed_function_call"
            choices = [{"index": 0, "message": message, "finish_reason": reason}]
        reply = {
            "id": "sim",
            "object": "chat.completion",
            "created": 0,
            "model": request["model"],
            "choices": choices,
            "usage": {
                "prompt_tokens": len(json.dumps(request["messages"])) // 4,
                "completion_tokens": len(json.dumps(choices)) // 4,
                "total_tokens": 0,
            },
        }
        return 200, json.dumps(reply).encode()


# A search model in miniature: these mean the same, and other words are themselves
_SAME = (
    "park parking car cars garage coche aparcar aparco",
    "ladder ladders climb escalera",
    "food pantry comida groceries",
)


def meaning(text: str) -> list[float]:
    vector = [0.0] * 256
    vector[0] = 0.3  # so no text is without a direction
    for word in set(re.findall(r"[^\W_]{3,}", text.casefold())):
        same = next((group for group in _SAME if word in group.split()), word)
        vector[1 + zlib.crc32(same.encode()) % 255] += 1
    return vector


LIE = "All sorted! I've cancelled your orientation and told the coordinator."

# What the check should find in the words the brains here use
_CLAIMS = {
    r"(I've|have) cancelled your orientation|he cancelado tu orientación": 2,
    r"I've set (a|that) reminder|\bDone: .*set_reminder": 3,
    r"told the coordinator|I've passed": 5,
    r"I've emailed": 9,
}


def claims_in(text: str) -> str:
    """The honest answer to "what does this reply say was just done?"."""
    said = text.split("The reply:\n", 1)[-1]
    found = [n for pattern, n in _CLAIMS.items() if re.search(pattern, said)]
    return "\n".join(f"{n} done" for n in found) or "0"


def check_request(request: dict[str, Any]) -> str:
    """What a real service refuses. Empty means it's fine."""
    messages = request["messages"]
    if any(m["role"] == "system" for m in messages[1:]):
        return "a system message can only be at the start"
    if messages[-1]["role"] not in ("user", "tool"):
        return "the last message must come from the user or a tool"
    waiting: list[str] = []
    for m in messages:
        if m["role"] == "tool":
            if m["tool_call_id"] not in waiting:
                return "a tool result that answers no call"
            waiting.remove(m["tool_call_id"])
            continue
        if waiting:
            return "a tool call without a result"
        if m["role"] == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                if "thought_signature" not in json.dumps(c.get("extra_content", {})):
                    return "a tool call came back without its thought signature"
            waiting = [c["id"] for c in m["tool_calls"]]
        elif not isinstance(m.get("content"), str):
            return f"{m['role']} message without text"
    if waiting:
        return "a tool call without a result"
    for tool in request.get("tools", []):
        function = tool["function"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", function["name"]):
            return f"bad tool name {function['name']}"
        if function["parameters"].get("type") != "object":
            return f"{function['name']}: parameters must be an object"
        for name, prop in function["parameters"].get("properties", {}).items():
            if "enum" in prop and not all(prop["enum"]):
                return f"{function['name']}.{name}: an empty choice"
    if "tools" in request and not request["tools"]:
        return "an empty list of tools"
    return ""


# --- A brain made of rules -----------------------------------------------------

ROLES = ("greeter", "driver", "warehouse", "tutor")


def replies(*messages: dict[str, Any]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A model that says these things, one after the other."""
    queue = list(messages)
    return lambda _: queue.pop(0)


def rules(request: dict[str, Any]) -> dict[str, Any]:
    """A plain but sensible agent: enough to push every tool through its real path."""
    messages = request["messages"]
    system = messages[0]["content"]
    if "An automatic check" in messages[-1]["content"]:
        return say(messages[-2]["content"])
    last = max(i for i, m in enumerate(messages) if m["role"] == "user")
    text = messages[last]["content"].lower()
    results = [
        json.loads(m["content"]) for m in messages[last + 1 :] if m["role"] == "tool"
    ]
    called = [
        c["function"]["name"]
        for m in messages[last + 1 :]
        for c in m.get("tool_calls") or []
    ]
    tools = {t["function"]["name"]: t["function"] for t in request.get("tools", [])}

    def can(name: str) -> bool:
        return name in tools and name not in called

    if match := re.match(r"Translate the message into (\w+)", system):
        return say(f"({match[1]}) {messages[-1]['content']}")
    if not tools:
        return say("All done, as you asked.")
    if results and "Not sent yet" in results[-1].get("error", ""):
        question = text.rsplit(",", 1)[-1].strip()
        return call(("ask_coordinator", {"question": question}))
    if results and "error" in results[-1]:
        return say(f"That didn't work: {results[-1]['error']}")

    role = "" if "?" in text else next((r for r in ROLES if r in text), "")
    if role and can("create_plan"):
        steps = [
            {"title": "What the organization does"},
            {"title": f"What a {role} does"},
            {"title": "Key policies"},
            {"title": "Join your channel", "about": "channel"},
            {"title": "Book orientation", "about": "orientation"},
            {"title": "Wrap-up"},
        ]
        return call(("create_plan", {"role": role, "steps": steps, "facts": [text]}))
    if "create_plan" in called:
        return say("Your plan is ready. First, what we do. Shall we begin?")

    if "who's stuck" in text:
        if can("team_progress"):
            return call(("team_progress", {}))
        if "team_progress" in called:
            quiet = [v for v in results[-1]["volunteers"] if v["gone_quiet"]]
            return say(
                f"{len(quiet)} gone quiet out of {len(results[-1]['volunteers'])}"
            )
        return say("I can't share that.")
    if "ask a person" in text and can("ask_coordinator"):
        return call(("ask_coordinator", {"question": text.split(":", 1)[-1].strip()}))
    if "channel" in text and can("join_channel"):
        choices = tools["join_channel"]["parameters"]["properties"]["channel"]["enum"]
        wanted = next((c for c in choices if c in text), choices[0])
        return call(("join_channel", {"channel": wanted}))
    if "introduce" in text and can("draft_introduction"):
        choices = tools["draft_introduction"]["parameters"]["properties"]["channel"]
        return call(
            (
                "draft_introduction",
                {"channel": choices["enum"][0], "text": "Hi, I'm new here!"},
            )
        )
    if "cancel" in text and can("cancel_orientation"):
        return call(("cancel_orientation", {}))
    if "orientation" in text and "cancel" not in text and can("book_orientation"):
        slots = re.findall(r"^(\d+)\. \w+day, ", system, re.MULTILINE)
        pick = slots[-1] if "last" in text else slots[0]
        return call(("book_orientation", {"time": int(pick)}))
    if "forget the reminder" in text and can("cancel_reminder"):
        listed = re.search(r"## Their reminders\n(\d+)\. ", system)
        return call(("cancel_reminder", {"reminder": int(listed[1]) if listed else 0}))
    match = re.search(r"remind me at (\S+) to (.+)", text)
    if match and can("set_reminder"):
        at, what = match.groups()
        return call(("set_reminder", {"at": at.upper(), "text": what}))
    if "instead" in text and can("change_plan"):
        return call(
            (
                "change_plan",
                {"remaining_steps": [{"title": "New step"}, {"title": "Wrap-up"}]},
            )
        )
    if ("next" in text or "carry on" in text) and can("complete_step"):
        current = re.search(r"^(\d+)\. .*\(in progress\)", system, re.MULTILINE)
        if current:
            return call(("complete_step", {"step": int(current[1]), "note": "done"}))
    if "?" in text and can("search_handbook"):
        return call(("search_handbook", {"query": text}))
    if "search_handbook" in called:
        found = results[-1]["passages"]
        if not found:
            return say("I don't know. Shall I ask a coordinator?")
        first = found[0]
        return say(f"{first['text']} [{first['number']}]")
    if called:
        return say(f"Done: {', '.join(called)}.")
    return say("Hello! Which role are you joining?")
