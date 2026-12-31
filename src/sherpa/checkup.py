"""Try the settings once and say in words what's wrong with them."""

from __future__ import annotations

import json
import tempfile
import time
import uuid
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from sherpa.ai import AIError, backup_choice, first_choice
from sherpa.ai.providers import connect, place_of
from sherpa.ai.search_models import search_choice, search_model
from sherpa.application import web_client
from sherpa.places import HERE
from sherpa.plugins import PluginError, read_servers
from sherpa.plugins.connection import Connection
from sherpa.vectors import STORES, VectorStoreError, check_settings

if TYPE_CHECKING:
    from sherpa.ai.model import Model
    from sherpa.ai.providers import Choice
    from sherpa.settings import Settings

AGENT_SCOPE = "assistant:write"  # optional: Sherpa works without it
TOO_SLOW = 45  # seconds for one message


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
        check_bot_token(settings),
        check_app_token(settings),
        *check_models(settings),
        *check_search(settings),
        *check_plugins(settings),
        check_folder(settings),
    ]
    for ok, text in results:
        print(f"{'✓' if ok else '✗'} {text}")
    return 0 if all(ok for ok, _ in results) else 1


def check_bot_token(settings: Settings) -> tuple[bool, str]:
    if not settings.slack_bot_token.startswith("xoxb-"):
        return False, "SLACK_BOT_TOKEN: missing, or doesn't start with xoxb-"
    try:
        response = web_client(settings).auth_test()
    except Exception as e:
        return False, f"SLACK_BOT_TOKEN: Slack refused it ({reason(e)})"
    headers = {k.lower(): v for k, v in response.headers.items()}
    granted = set(str(headers.get("x-oauth-scopes", "")).replace(" ", "").split(","))
    wanted = set(manifest()["oauth_config"]["scopes"]["bot"])
    if missing := sorted(wanted - granted - {AGENT_SCOPE}):
        return False, (
            f"SLACK_BOT_TOKEN: works, but lacks {', '.join(missing)}. Reinstall the "
            "app to the workspace from its settings page."
        )
    return True, f"SLACK_BOT_TOKEN: connected to {response['team']}"


def check_app_token(settings: Settings) -> tuple[bool, str]:
    if not settings.slack_app_token.startswith("xapp-"):
        return False, "SLACK_APP_TOKEN: missing, or doesn't start with xapp-"
    try:
        web_client(settings).apps_connections_open(app_token=settings.slack_app_token)
    except Exception as e:
        return False, f"SLACK_APP_TOKEN: Slack refused it ({reason(e)})"
    return True, "SLACK_APP_TOKEN: Socket Mode works"


def check_models(settings: Settings) -> list[tuple[bool, str]]:
    try:
        first, backup = first_choice(settings), backup_choice(settings)
        found = [
            check_model(first, connect(first, settings, think=settings.ai_think), "AI")
        ]
        if backup:
            found.append(check_model(backup, connect(backup, settings), "Backup AI"))
    except AIError as e:
        return [(False, f"AI: {e}")]
    return found


def check_search(settings: Settings) -> list[tuple[bool, str]]:
    """The search model and the place for its vectors. Words alone are fine too."""
    try:
        chosen, model = search_choice(settings), search_model(settings)
        if chosen is None or model is None:
            return [(True, "Search: by words alone")]
        started = time.monotonic()
        model.embed_question("Where can I park?", timeout=60)
        took = time.monotonic() - started
    except Exception as e:
        return [(False, f"Search model: no answer ({reason(e)})")]
    found = [
        (
            True,
            f"Search model {chosen.name}: works, in {took:.1f} seconds the first time, "
            f"and questions go to {chosen.goes_to}",
        )
    ]
    if settings.vector_store:
        found.append(check_vector_store(settings))
    return found


def check_vector_store(settings: Settings) -> tuple[bool, str]:
    """Put something in, find it again and take it out."""
    name = settings.vector_store.capitalize()
    try:
        check_settings(settings)
        vectors = STORES[settings.vector_store](
            settings.vector_store_url,
            f"sherpa_check_{uuid.uuid4().hex[:8]}",
            api_key=settings.vector_store_api_key,
        )
        item = str(uuid.uuid4())
        vectors.add({item: [1.0, 0.0]})
        found = vectors.nearest([1.0, 0.0], 1)
        vectors.drop()
    except Exception as e:
        return False, f"{name}: {reason(e)}"
    if [*found] != [item]:
        return False, f"{name}: answers, but doesn't find what was put in"
    place = place_of(settings.vector_store_url)
    return True, f"{name}: works, {'on' if place == HERE else 'at'} {place}"


def check_model(choice: Choice, model: Model, label: str) -> tuple[bool, str]:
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
        return False, f"{name}: no answer ({reason(e)})"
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


def check_plugins(settings: Settings) -> list[tuple[bool, str]]:
    """Start each one and ask what it can do. Nothing is switched on by this."""
    try:
        servers = read_servers(
            settings.plugins_dir / "plugins.toml", env_file=Path(".env")
        )
    except PluginError as e:
        return [(False, f"Plugins: {e}")]
    found = []
    for server in servers:
        connection = Connection(server)
        try:
            connection.open()
            count = len(connection.tools())
        except PluginError as e:
            found.append((False, f"Plugin {e}"))
        else:
            tools = "tool" if count == 1 else "tools"
            found.append((True, f"Plugin {server.name}: works, with {count} {tools}"))
        finally:
            connection.close()
    return found


def check_folder(settings: Settings) -> tuple[bool, str]:
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=settings.data_dir):
            pass
    except OSError as e:
        return False, f"Data folder {settings.data_dir}: can't write to it ({e})"
    return True, f"Data folder {settings.data_dir}: ready"


def reason(error: Exception) -> str:
    if isinstance(
        error, AIError | VectorStoreError | PluginError
    ):  # written for people already
        return str(error)
    response = getattr(error, "response", None)
    if response is not None and hasattr(response, "get"):
        return str(response.get("error") or type(error).__name__)
    return f"{type(error).__name__}: {str(error)[:200]}"
