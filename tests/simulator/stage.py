"""Let real models play the parts, without an API key.

Requests for the AI model and lines for the volunteers go through files in a folder,
so anything that can read and write files can answer: a person, or another AI agent.

    python -m tests.simulator.stage evals FOLDER [SHARD/SHARDS]   run the evals
    python -m tests.simulator.stage world FOLDER                  run a workspace
    python -m tests.simulator.stage think FOLDER                  wait for a request
    python -m tests.simulator.stage reply FOLDER ID < reply.json  answer it
    python -m tests.simulator.stage do FOLDER COMMAND [ARG...]    act in the workspace

A reply is {"text": "..."} or {"tool_calls": [{"name": "...", "arguments": {...}}]}.
Commands: join ID NAME [LOCALE], say ID TEXT, press ID BUTTON,
answer TEXT [share [QUESTION]],
wait HOURS, home ID.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from sherpa.ai.model import Reply, ToolCall
from tests.simulator.ai import call, say

PATIENCE = 900


def _write(path: Path, value: Any) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, ensure_ascii=False))
    part.rename(path)


def _exchange(folder: Path, kind: str, value: Any) -> Any:
    """Leave a request and wait for its answer."""
    name = f"{time.time_ns()}-{uuid.uuid4().hex[:6]}"
    _write(folder / f"{name}.{kind}", value)
    answer = folder / f"{name}.done"
    deadline = time.monotonic() + PATIENCE
    while not answer.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"nobody answered {name}")
        time.sleep(0.05)
    return json.loads(answer.read_text())


class StagedModel:
    """An AI model played by whoever answers in the folder."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def reply(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> Reply:
        got = _exchange(self._folder, "ask", {"messages": messages, "tools": tools})
        return Reply(
            text=got.get("text") or "",
            tool_calls=tuple(
                ToolCall(
                    f"call-{uuid.uuid4().hex[:8]}",
                    c["name"],
                    json.dumps(c["arguments"]),
                )
                for c in got.get("tool_calls") or []
            ),
        )


def staged_brain(folder: Path) -> Any:
    """The same, behind the simulated AI service."""

    def brain(request: dict[str, Any]) -> dict[str, Any]:
        got = _exchange(
            folder,
            "ask",
            {"messages": request["messages"], "tools": request.get("tools", [])},
        )
        if calls := got.get("tool_calls"):
            message = call(*[(c["name"], c["arguments"]) for c in calls])
            return {**message, "content": got.get("text") or None}
        return say(got.get("text") or "")

    return brain


def think(folder: Path) -> int:
    """Print the oldest unanswered request, waiting for one if there's none."""
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        if (folder / "finished").exists():
            print("FINISHED")
            return 0
        for path in sorted(folder.glob("*.ask")):
            if (
                path.with_suffix(".done").exists()
                or path.with_suffix(".taken").exists()
            ):
                continue
            path.with_suffix(".taken").touch()
            request = json.loads(path.read_text())
            print(f"ID {path.stem}")
            for message in request["messages"]:
                print(f"--- {message['role']}")
                if message.get("content"):
                    print(message["content"])
                for c in message.get("tool_calls") or []:
                    print(
                        f"called {c['function']['name']} {c['function']['arguments']}"
                    )
            print("--- tools you may call now")
            for tool in request["tools"]:
                f = tool["function"]
                print(f"{f['name']}: {f['description']}")
                print(f"  {json.dumps(f['parameters'], ensure_ascii=False)}")
            if not request["tools"]:
                print("none, answer in words")
            return 0
        time.sleep(0.1)
    print("NOTHING YET, run think again")
    return 0


def world(folder: Path) -> None:
    """A workspace that takes commands until it's told to end."""
    from tests.simulator.website import page
    from tests.simulator.world import COORDINATOR, World

    with World(folder / "data", brain=staged_brain(folder), ai_timeout=PATIENCE) as w:
        handbook = Path("src/sherpa/demo/handbook.md").read_text()
        parts = [p.partition("\n") for p in handbook.split("# ")[1:]]
        w.website.pages.clear()
        for title, _, body in parts:
            path = "/" + title.lower().replace(" ", "-")
            w.website.pages[path] = page(title, *body.splitlines())
        w.website.pages["/"] = page(
            "Riverside Food Shelf", "Welcome.", links=tuple(w.website.pages)
        )
        w.set_up(capacity="3")
        shown: dict[str, int] = {}

        def new_for(user: str) -> str:
            seen = w.slack.seen_by(user)
            fresh = seen[shown.get(user, 0) :]
            shown[user] = len(seen)
            lines = []
            for m in fresh:
                for t in m.tasks:
                    if t["status"] != "in_progress":
                        lines.append(f"[{t['status']}: {t['title']}]")
                if m.files:
                    lines.append(f"[file: {m.files[0]['name']}]")
                if m.text:
                    lines.append(m.text)
                buttons = [
                    f"{e['text']['text']} = {e['action_id']}"
                    for b in m.blocks
                    for e in b.get("elements", [])
                    if e.get("type") == "button"
                ]
                if buttons:
                    lines.append(f"[buttons: {', '.join(buttons)}]")
            return "\n".join(lines) or "(nothing new)"

        def act(command: list[str]) -> str:
            name, *args = command
            if name == "join":
                w.slack.join(args[0], args[1], locale=args[2] if args[2:] else "en-US")
                w.settle(PATIENCE)
                return new_for(args[0])
            if name == "say":
                w.slack.say(args[0], args[1])
                w.settle(PATIENCE)
                return new_for(args[0])
            if name == "press":
                message = next(
                    m
                    for m in reversed(w.slack.seen_by(args[0]))
                    if args[1] in json.dumps(m.blocks)
                )
                w.slack.press(args[0], args[1], message=message)
                w.settle(PATIENCE)
                return new_for(args[0])
            if name == "answer":
                message = next(
                    m
                    for m in reversed(w.slack.seen_by(COORDINATOR))
                    if "answer_question" in json.dumps(m.blocks)
                )
                w.slack.press(COORDINATOR, "answer_question", message=message)
                share = [{"value": "share"}] if "share" in args[1:] else []
                form = w.slack.last_view(COORDINATOR)
                values: dict[str, Any] = {"answer": args[0], "share": share}
                if args[2:]:
                    values["question"] = args[2]
                w.slack.submit(COORDINATOR, form, values)
                w.settle(PATIENCE)
                return new_for(COORDINATOR)
            if name == "wait":
                w.pass_time(hours=float(args[0]))
                return f"It's {w.clock():%A %B %d, %H:%M} UTC"
            if name == "home":
                view = w.slack.open_home(args[0])
                return "\n".join(
                    b["text"]["text"] for b in view["blocks"] if "text" in b
                )
            return f"no such command: {name}"

        while not (folder / "finished").exists():
            for path in sorted(folder.glob("*.act")):
                if path.with_suffix(".done").exists():
                    continue
                try:
                    out = act(json.loads(path.read_text()))
                except Exception as e:
                    out = f"{type(e).__name__}: {e}"
                _write(path.with_suffix(".done"), out)
                with (folder / "transcript.txt").open("a") as log:
                    log.write(f"\n> {' '.join(json.loads(path.read_text()))}\n{out}\n")
            time.sleep(0.05)
        w.check()


def main(args: list[str]) -> int:
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        os.environ.pop(name, None)  # everything here is on this computer
    command, folder, *rest = args
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    if command == "think":
        return think(path)
    if command == "reply":
        _write(path / f"{rest[0]}.done", json.loads(sys.stdin.read()))
        return think(path)
    if command == "do":
        print(_exchange(path, "act", rest))
        return 0
    if command == "world":
        world(path)
        return 0
    if command == "evals":
        from sherpa import evals

        shard, shards = (int(x) for x in (rest or ["1/1"])[0].split("/"))
        everything = evals.load_cases()
        evals.load_cases = lambda _="": everything[shard - 1 :: shards]  # type: ignore[assignment]
        code = evals.run_evals(
            StagedModel(path), name="staged", out=path / "results.json", parallel=2
        )
        (path / "finished").touch()
        return code
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
