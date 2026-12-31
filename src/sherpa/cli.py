"""The ``sherpa`` command."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import tempfile
import threading
import time
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from sherpa.agent.loop import Agent
from sherpa.ai import AIError, ai_model, backup_choice, first_choice
from sherpa.ai.providers import connect
from sherpa.ai.search_models import search_model
from sherpa.application import Application, web_client
from sherpa.jobs import Jobs, Services
from sherpa.places import Places
from sherpa.search import Search
from sherpa.settings import Settings
from sherpa.store import Store, utc_now
from sherpa.worker import Worker

if TYPE_CHECKING:
    from sherpa.ai.model import Model
    from sherpa.ai.providers import Choice

logger = logging.getLogger("sherpa")

AGENT_SCOPE = "assistant:write"  # optional: Sherpa works without it
TOO_SLOW = 45  # seconds for one message


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sherpa", description="Walks new volunteers through onboarding in Slack."
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("run", help="start Sherpa (the default)")
    commands.add_parser("check", help="test the keys and permissions")
    link = commands.add_parser("link", help="print the link that creates the Slack app")
    link.add_argument(
        "--plain",
        action="store_true",
        help="without Slack's agent features, for a workspace that refuses them",
    )
    commands.add_parser("demo", help="a scripted tour in the terminal, no keys needed")
    commands.add_parser("chat", help="talk to it in the terminal with your AI key")
    trace = commands.add_parser("trace", help="show what it did for recent messages")
    trace.add_argument("count", nargs="?", type=int, default=5)
    evals = commands.add_parser("eval", help="test the AI model on the example cases")
    evals.add_argument("--only", default="", help="run cases whose name has this in it")
    evals.add_argument(
        "--search", action="store_true", help="test the search instead, in seconds"
    )
    evals.add_argument("--out", type=Path, help="save the results as JSON")
    evals.add_argument(
        "--compare", type=Path, nargs="+", help="print saved results as one table"
    )
    evals.add_argument("--repeat", type=int, default=1, help="run each case this often")

    options = parser.parse_args(arguments)
    settings = Settings()
    match options.command:
        case "check":
            return check(settings)
        case "link":
            print(app_link(plain=options.plain))
            return 0
        case "demo":
            return demo()
        case "chat":
            return chat(settings)
        case "trace":
            return show_trace(settings, options.count)
        case "eval":
            from sherpa.evals import compare, run_evals

            if options.compare:
                print(compare(options.compare))
                return 0

            if options.search:
                from sherpa.evals.searching import run_search_eval

                return run_search_eval(search_model(settings))

            return run_evals(
                ai_model(settings),
                name=first_choice(settings).name,
                only=options.only,
                out=options.out,
                repeat=options.repeat,
                # One computer runs one at a time, and remembers the part they share
                parallel=1 if settings.ai_provider == "ollama" else 4,
            )
    return run(settings)


# --- Running -------------------------------------------------------------------


def run(settings: Settings) -> int:
    """Connect to Slack and work until told to stop."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    needed = {
        "SLACK_BOT_TOKEN": settings.slack_bot_token,
        "SLACK_APP_TOKEN": settings.slack_app_token,
    }
    if missing := [name for name, value in needed.items() if not value]:
        print(f"Set {' and '.join(missing)} in .env first. See the README.")
        return 1
    lock = _only_one(settings.data_dir)
    if lock is None:
        print("Sherpa is already running with this data folder.")
        return 1

    stopping = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stopping.set())
    application = Application(settings)
    application.start()
    logger.info("Ready. Messages are answered in Slack.")
    if not application.store.setup().done:
        logger.info("Next: open Sherpa in Slack, go to its Home tab, and press Set up.")
    stopping.wait()

    logger.info("Finishing what's running, then stopping")
    application.stop()
    lock.close()
    return 0


def _only_one(data_dir: Path) -> Any:
    """Two copies on one database would answer everything twice."""
    data_dir.mkdir(parents=True, exist_ok=True)
    handle = (data_dir / "sherpa.lock").open("w")
    try:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:  # Windows has no flock
        pass
    except OSError:
        handle.close()
        return None
    return handle


# --- Checking ------------------------------------------------------------------


def manifest() -> dict[str, Any]:
    found: dict[str, Any] = json.loads(
        files("sherpa").joinpath("manifest.json").read_text()
    )
    return found


def app_link(*, plain: bool = False) -> str:
    """Opens Slack's "create an app" page with everything filled in."""
    app = manifest()
    if plain:
        del app["features"]["agent_view"]
        app["oauth_config"]["scopes"]["bot"].remove(AGENT_SCOPE)
        app["settings"]["event_subscriptions"]["bot_events"].remove(
            "agent_session_stopped"
        )
    compact = json.dumps(app, separators=(",", ":"))
    return f"https://api.slack.com/apps?new_app=1&manifest_json={quote(compact)}"


def check(settings: Settings) -> int:
    """Try each key once and say what's wrong in words."""
    results = [
        _check_bot_token(settings),
        _check_app_token(settings),
        *_check_models(settings),
        _check_folder(settings),
    ]
    for ok, text in results:
        print(f"{'✓' if ok else '✗'} {text}")
    return 0 if all(ok for ok, _ in results) else 1


def _check_bot_token(settings: Settings) -> tuple[bool, str]:
    if not settings.slack_bot_token.startswith("xoxb-"):
        return False, "SLACK_BOT_TOKEN: missing, or doesn't start with xoxb-"
    try:
        response = web_client(settings).auth_test()
    except Exception as e:
        return False, f"SLACK_BOT_TOKEN: Slack refused it ({_reason(e)})"
    headers = {k.lower(): v for k, v in response.headers.items()}
    granted = set(str(headers.get("x-oauth-scopes", "")).replace(" ", "").split(","))
    wanted = set(manifest()["oauth_config"]["scopes"]["bot"])
    if missing := sorted(wanted - granted - {AGENT_SCOPE}):
        return False, (
            f"SLACK_BOT_TOKEN: works, but lacks {', '.join(missing)}. Reinstall the "
            "app to the workspace from its settings page."
        )
    return True, f"SLACK_BOT_TOKEN: connected to {response['team']}"


def _check_app_token(settings: Settings) -> tuple[bool, str]:
    if not settings.slack_app_token.startswith("xapp-"):
        return False, "SLACK_APP_TOKEN: missing, or doesn't start with xapp-"
    try:
        web_client(settings).apps_connections_open(app_token=settings.slack_app_token)
    except Exception as e:
        return False, f"SLACK_APP_TOKEN: Slack refused it ({_reason(e)})"
    return True, "SLACK_APP_TOKEN: Socket Mode works"


def _check_models(settings: Settings) -> list[tuple[bool, str]]:
    try:
        first, backup = first_choice(settings), backup_choice(settings)
        found = [
            _check_model(first, connect(first, settings, think=settings.ai_think), "AI")
        ]
        if backup:
            found.append(_check_model(backup, connect(backup, settings), "Backup AI"))
    except AIError as e:
        return [(False, f"AI: {e}")]
    return found


def _check_model(choice: Choice, model: Model, label: str) -> tuple[bool, str]:
    """Ask a question the size of a real one. Not every model can use tools, and not
    every computer can run one fast enough for somebody who's waiting."""
    from sherpa.evals import load_cases, run_case

    name = f"{label} {choice.name}"
    where = f"messages go to {choice.goes_to}"
    cases = [c for c in load_cases() if c["name"] in ("sets a reminder", "parking")]
    try:
        run_case(model, cases[0])  # the first one also loads the model
        started = time.monotonic()
        results = [run_case(model, case) for case in cases]
        seconds = (time.monotonic() - started) / len(cases)
        for result in results:
            if result.error:
                raise result.error
    except Exception as e:
        return False, f"{name}: no answer ({_reason(e)})"
    if not all(r.passed for r in results):
        return False, (
            f"{name}: answers, but got an easy question wrong. Try a larger model, or "
            "a cloud service with a key."
        )
    if seconds > TOO_SLOW:
        return False, (
            f"{name}: right, but takes {seconds:.0f} seconds a message on this "
            "computer. Try a smaller model, AI_THINK=off, or a cloud service with a key."
        )
    return True, (
        f"{name}: right, in {seconds:.0f} seconds a message, and {where}. For a full "
        "test, run: sherpa eval"
    )


def _check_folder(settings: Settings) -> tuple[bool, str]:
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=settings.data_dir):
            pass
    except OSError as e:
        return False, f"Data folder {settings.data_dir}: can't write to it ({e})"
    return True, f"Data folder {settings.data_dir}: ready"


def _reason(error: Exception) -> str:
    response = getattr(error, "response", None)
    if response is not None and hasattr(response, "get"):
        return str(response.get("error") or type(error).__name__)
    return f"{type(error).__name__}: {str(error)[:200]}"


# --- Trying it out -------------------------------------------------------------


def demo() -> int:
    """Play the scripted tour through the real agent."""
    from sherpa.demo.tour import TOUR, ScriptedModel

    model = ScriptedModel([reply for _, replies in TOUR for reply in replies])
    with tempfile.TemporaryDirectory() as folder:
        send = _terminal(Path(folder), model)
        for line, _ in TOUR:
            print(f"\nAna: {line}")
            send(line)
    print("\nThat was scripted. To talk to it yourself: sherpa chat")
    return 0


def chat(settings: Settings) -> int:
    """Talk to Sherpa as a new volunteer at a made-up food shelf."""
    print("You're Ana, a new volunteer at Riverside Food Shelf. Press Ctrl+D to leave.")
    with tempfile.TemporaryDirectory() as folder:
        send = _terminal(Path(folder), ai_model(settings))
        while True:
            try:
                line = input("\nAna: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if line:
                send(line)


def _terminal(folder: Path, model: Model) -> Any:
    """A workspace that lives in the terminal. Returns a function to write to it."""
    from sherpa.demo import COORDINATOR, SETUP, fill
    from sherpa.demo.tour import readable
    from sherpa.slack.client import SlackUser
    from sherpa.slack.offline import OfflineSlack

    local = datetime.now().astimezone()
    store = Store(folder / "sherpa.db")
    fill(store, now=local)
    slack = OfflineSlack(
        store,
        users={
            "UANA": SlackUser("UANA", "Ana"),
            COORDINATOR: SlackUser(COORDINATOR, "Dana", is_admin=True),
        },
        channels=SETUP.channels,
        show=lambda line: print(readable(line)),
    )
    services = Services(
        settings=Settings(messages_per_person_per_day=1000),
        store=store,
        slack=slack,
        agent=Agent(model),
        model=model,
        places=Places(store, []),
        search=Search(store),
        now=utc_now,
    )
    worker = Worker(store, Jobs(services))
    count = 0

    def send(text: str) -> None:
        nonlocal count
        count += 1
        ts = f"{1_800_000_000 + count}.000000"
        store.add_job(
            key=f"message:DANA_A:{ts}",
            user_id="UANA",
            kind="message",
            payload={"channel": "DANA", "ts": ts, "thread_ts": "", "text": text},
        )
        while worker.run_next():
            pass

    return send


def show_trace(settings: Settings, count: int) -> int:
    """What happened for each recent message: tools, tokens and time. No message text."""
    if not settings.database_path.exists():
        print("Nothing yet.")
        return 0
    store = Store(settings.database_path)
    for row in reversed(store.recent_jobs(count)):
        took = ""
        if row["started_at"] and row["finished_at"]:
            start = datetime.fromisoformat(row["started_at"])
            seconds = (
                datetime.fromisoformat(row["finished_at"]) - start
            ).total_seconds()
            took = f", {seconds:.1f}s"
        print(
            f"#{row['id']} {row['kind']} {row['status']} (try {row['tries']}{took}, "
            f"{row['model_calls']} model calls, "
            f"{row['tokens_in']} tokens in, {row['tokens_out']} out"
            + (f", {row['answered_by']}" if row["answered_by"] else "")
            + ")"
        )
        if row["error"]:
            print(f"    error: {row['error']}")
        for action in store.actions(row["id"]):
            result = action.result or {}
            outcome = result.get("error") or (
                f"{len(result['passages'])} passages" if "passages" in result else "ok"
            )
            print(f"    {action.tool}: {outcome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
