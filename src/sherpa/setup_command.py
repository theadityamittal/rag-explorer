"""``sherpa setup``: every choice in one conversation, each one tried on the spot.

Enter keeps what's there, so running it again is also how anything is changed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from getpass import getpass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from sherpa import checkup, envfile
from sherpa.ai import AIError, backup_choice, first_choice
from sherpa.ai.providers import PROVIDERS, connect
from sherpa.ai.search_models import DEFAULTS, OFF, search_choice, search_model
from sherpa.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable

IN_DOCKER = Path("/.dockerenv")
SEARCH_SIZE = "about 620 MB"


@dataclass
class Setup:
    """The conversation. What it asks with can be swapped, so tests can answer."""

    path: Path = Path(".env")
    ask: Callable[[str], str] = input
    ask_secret: Callable[[str], str] = getpass
    changed: dict[str, str] = field(default_factory=dict)

    # --- Asking ----------------------------------------------------------------

    def settings(self) -> Settings:
        """What's in the file, with what was answered so far."""
        known = Settings.model_fields
        answers = {
            name.lower(): value or known[name.lower()].get_default()
            for name, value in self.changed.items()
            if name.lower() in known  # Docker has one of its own in there
        }
        saved = Settings(_env_file=self.path)  # type: ignore[call-arg]
        return saved.model_copy(update=answers)

    def choose(self, question: str, options: list[tuple[str, str]], now: int) -> int:
        """A numbered list. Enter takes the one that's marked."""
        print(f"\n{question}")
        for i, (name, note) in enumerate(options):
            mark = "*" if i == now else " "
            print(f" {mark}{i + 1}. {name}" + (f": {note}" if note else ""))
        while True:
            answer = self.ask(f"Number, or Enter for {now + 1}: ").strip()
            if not answer:
                return now
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return int(answer) - 1
            print(f"Please type a number from 1 to {len(options)}.")

    def text(self, question: str, now: str = "") -> str:
        answer = self.ask(question + (f" (Enter for {now})" if now else "") + ": ")
        return answer.strip() or now

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} (Enter for yes, n for no): ").strip().lower() in (
            "",
            "y",
            "yes",
        )

    def secret(self, name: str, question: str) -> None:
        """What's typed isn't shown. Enter keeps the one that's there."""
        there = getattr(self.settings(), name.lower())
        note = "Enter keeps the one you have" if there else "it won't show as you paste"
        typed = self.ask_secret(f"{question} ({note}): ").strip()
        while typed and not envfile.can_hold(typed):
            print("  That has quotes or line breaks that can't be saved. Once more:")
            typed = self.ask_secret(f"{question}: ").strip()
        if typed:
            self.changed[name] = typed

    def until_it_works(
        self, ask: Callable[[], None], check: Callable[[Settings], tuple[bool, str]]
    ) -> None:
        """Ask, try, and ask again as long as they want to."""
        while True:
            ask()
            print("  Trying it…")
            works, words = check(self.settings())
            print(f"  {'✓' if works else '✗'} {words}")
            if works or not self.yes("  Try again?"):
                return

    # --- The conversation ------------------------------------------------------

    def run(self) -> int:
        print("This sets up Sherpa. Nothing is saved until the end.")
        try:
            self.slack()
            self.ai()
            self.search()
            self.vectors()
            self.backup()
        except (EOFError, KeyboardInterrupt):
            print("\nStopped. Nothing was changed.")
            return 1
        envfile.change(self.path, self.changed)
        print(
            f"\nSaved in {self.path}. One last look at all of it, which can take a few"
        )
        print("minutes the first time a local model is used:\n")
        settings = self.settings()
        if self.changed.get("COMPOSE_PROFILES"):  # it isn't running yet
            settings = settings.model_copy(update={"vector_store": ""})
        result = checkup.check(settings)
        run = "docker compose up -d" if IN_DOCKER.exists() else "sherpa run"
        if result == 0:
            print(f"\nReady. Start it, or restart it, with: {run}")
            print("Then open Sherpa in Slack, go to its Home tab and press Set up.")
            if {"AI_PROVIDER", "AI_MODEL"} & self.changed.keys():
                print(
                    "If it was set up before, a new AI model takes a test first. Until "
                    "it passes,\nthe one you had goes on answering. The result comes in "
                    "Slack."
                )
        else:
            print("\nSome of it doesn't work yet. Run this again to change it.")
        return result

    def slack(self) -> None:
        now = self.settings()
        if now.slack_bot_token and now.slack_app_token:
            if (
                self.choose(
                    "Slack", [("Keep the tokens you have", ""), ("New ones", "")], 0
                )
                == 0
            ):
                return
        else:
            print("\nSlack: create the app with this link, which fills everything in.")
            print("Choose your workspace, then Create.\n")
            print(checkup.app_link())
            print(
                "\nThen on your new app's page:\n"
                "  1. Basic Information, App-Level Tokens, Generate. Add "
                "connections:write. Copy the token.\n"
                "  2. Install App, Install to Workspace. Copy the token.\n"
            )
        self.until_it_works(
            lambda: self.secret("SLACK_APP_TOKEN", "The first one, xapp-…"),
            checkup.check_app_token,
        )
        self.until_it_works(
            lambda: self.secret("SLACK_BOT_TOKEN", "The second one, xoxb-…"),
            checkup.check_bot_token,
        )

    def ai(self) -> None:
        kinds = ["ollama", "gemini", "openai", "compatible", "litellm"]
        now = self.settings().ai_provider
        picked = kinds[
            self.choose(
                "Which AI should answer?",
                [
                    (
                        "This computer, with Ollama",
                        "free, and messages stay here. Needs about 32 GB of memory",
                    ),
                    ("Gemini", "messages go to Google. Needs a key"),
                    ("OpenAI", "messages go to OpenAI. Needs a key"),
                    ("Another service", "any address in OpenAI's format"),
                    ("LiteLLM", "for many more. Installed separately, see the README"),
                ],
                kinds.index(now) if now in kinds else 0,
            )
        ]
        self._service("AI", picked, is_new=picked != now)

    def _service(self, prefix: str, provider: str, *, is_new: bool) -> None:
        """The model, address and key of one service, tried until it answers."""
        if is_new:  # nothing of the last one may end up at this one
            for name in ("MODEL", "API_KEY", "BASE_URL"):
                self.changed[f"{prefix}_{name}"] = ""
        self.changed[f"{prefix}_PROVIDER"] = provider
        if (prefix, provider) == ("AI", "ollama") and not self.settings().ai_think:
            self.changed["AI_THINK"] = "off"  # as in the test it passed
        low = prefix.lower()

        def ask() -> None:
            if provider == "compatible":
                there = getattr(self.settings(), f"{low}_base_url")
                self.changed[f"{prefix}_BASE_URL"] = self.text("Its address", there)
            if provider != "ollama":
                self.secret(f"{prefix}_API_KEY", "Its key")
            there = getattr(self.settings(), f"{low}_model") or (
                DEFAULTS.get(provider, "")
                if prefix == "SEARCH"
                else PROVIDERS[provider].model
            )
            self.changed[f"{prefix}_MODEL"] = self.text("Which model", there)
            if provider == "ollama":
                self._download(self.settings(), self.changed[f"{prefix}_MODEL"])

        checks = {"AI": _answers, "BACKUP_AI": _backup_answers, "SEARCH": _finds}
        self.until_it_works(ask, checks[prefix])

    def _download(self, settings: Settings, model: str) -> None:
        """Offer to get a model that Ollama doesn't have yet."""
        address = settings.ollama_url.rstrip("/")
        try:
            tags = httpx.get(f"{address}/api/tags", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            print(f"  Ollama isn't answering at {address}. Open it, or get it from")
            print("  https://ollama.com, and try again.")
            return
        there = {m["name"].removesuffix(":latest") for m in tags.get("models", [])}
        if model.removesuffix(":latest") in there:
            return
        size = {"inkling-2-mini": "about 20 GB", "embeddinggemma": SEARCH_SIZE}
        note = f", {size[model]}" if model in size else ""
        if self.yes(f"  Ollama doesn't have {model} yet. Download it now{note}?"):
            _pull(address, model)

    def search(self) -> None:
        settings = self.settings()
        same = settings.ai_provider in DEFAULTS
        options = [
            ("The same service as the answers", "simplest"),
            (
                "This computer, with Ollama",
                f"free, {SEARCH_SIZE}, works on most computers",
            ),
            ("Gemini", "your handbook and questions go to Google"),
            ("OpenAI", "your handbook and questions go to OpenAI"),
            ("Another service", "any address in OpenAI's format"),
            ("No, by words alone", "finds only what's worded the same"),
        ]
        kinds = ["", "ollama", "gemini", "openai", "compatible", OFF]
        now = settings.search_provider
        if not same:
            options, kinds = options[1:], kinds[1:]
        picked = kinds[
            self.choose(
                "Search by meaning finds “where do I leave my car” under Parking, in any\n"
                "language. Which model should do that?",
                options,
                self._search_now(kinds, now),
            )
        ]
        if picked == OFF:
            self.changed["SEARCH_PROVIDER"] = OFF
        elif picked:
            self._service("SEARCH", picked, is_new=picked != now)
        else:
            if now:  # what's left of another service. A model named by hand stays
                for name in ("PROVIDER", "MODEL", "API_KEY", "BASE_URL"):
                    self.changed[f"SEARCH_{name}"] = ""
            if settings.ai_provider == "ollama":
                self._download(settings, settings.search_model or DEFAULTS["ollama"])
            works, words = _finds(self.settings())
            print(f"  {'✓' if works else '✗'} {words}")

    def _search_now(self, kinds: list[str], now: str) -> int:
        """Where Enter leaves things as they are."""
        try:
            is_off = search_choice(self.settings()) is None
        except AIError:
            is_off = False
        kind = OFF if is_off else now
        return kinds.index(kind) if kind in kinds else 0

    def vectors(self) -> None:
        """Where search by meaning keeps its numbers."""
        settings = self.settings()
        try:
            if search_choice(settings) is None:
                self._no_vector_store()
                return
        except AIError:
            return
        kinds = ["", "chroma", "qdrant", "postgres"]
        now = settings.vector_store
        picked = kinds[
            self.choose(
                "Search by meaning needs a place for its numbers.",
                [
                    ("Sherpa's own file", "nothing to install, enough for most"),
                    ("Chroma", "free, on this computer or one you have"),
                    ("Qdrant", "one you have, or its cloud"),
                    ("Postgres with pgvector", "one you have"),
                ],
                kinds.index(now) if now in kinds else 0,
            )
        ]
        if not picked:
            self._no_vector_store()
            _say_what_stays(now)
            return
        if picked != now:
            self._no_vector_store()
            _say_what_stays(now)
        self.changed["VECTOR_STORE"] = picked

        def ask() -> None:
            there = self.settings().vector_store_url
            if picked == "postgres":  # its address has the password in it
                self.secret(
                    "VECTOR_STORE_URL",
                    "Its address, postgresql://name:password@host/db",
                )
                return
            usual = {"chroma": _own_chroma(), "qdrant": "http://localhost:6333"}
            address = self.text("Its address", there or usual[picked])
            self.changed["VECTOR_STORE_URL"] = address
            if address == _own_chroma() and IN_DOCKER.exists():
                # Docker then starts one along with Sherpa
                self.changed["COMPOSE_PROFILES"] = "chroma"
                print("  Docker will start Chroma together with Sherpa.")
                return
            self.secret("VECTOR_STORE_API_KEY", "Its key, or Enter for none")

        def check(settings: Settings) -> tuple[bool, str]:
            if self.changed.get("COMPOSE_PROFILES"):
                return True, "Chroma: on this computer"
            return checkup.check_vector_store(settings)

        self.until_it_works(ask, check)

    def _no_vector_store(self) -> None:
        for name in ("VECTOR_STORE", "VECTOR_STORE_URL", "VECTOR_STORE_API_KEY"):
            self.changed[name] = ""
        self.changed["COMPOSE_PROFILES"] = ""

    def backup(self) -> None:
        kinds = ["", "ollama", "gemini", "openai", "compatible", "litellm"]
        now = self.settings().backup_ai_provider
        picked = kinds[
            self.choose(
                "A second AI, for when the first one fails? Another company gets\n"
                "messages only after a coordinator allows it in Slack.",
                [
                    ("None", ""),
                    ("This computer, with Ollama", ""),
                    ("Gemini", ""),
                    ("OpenAI", ""),
                    ("Another service", ""),
                    ("LiteLLM", ""),
                ],
                kinds.index(now) if now in kinds else 0,
            )
        ]
        if picked:
            self._service("BACKUP_AI", picked, is_new=picked != now)
        else:
            for name in ("PROVIDER", "MODEL", "API_KEY", "BASE_URL"):
                self.changed[f"BACKUP_AI_{name}"] = ""


def _say_what_stays(store: str) -> None:
    if store:
        print(
            f"  The numbers in {store.capitalize()} stay there. To remove them, delete "
            "what starts with sherpa_ in it."
        )


def _answers(settings: Settings) -> tuple[bool, str]:
    return _says_something(settings, first_choice)


def _backup_answers(settings: Settings) -> tuple[bool, str]:
    return _says_something(settings, backup_choice)


def _says_something(settings: Settings, choice: Any) -> tuple[bool, str]:
    """A short hello. The real test comes at the end."""
    try:
        chosen = choice(settings)
        think = settings.ai_think if choice is first_choice else ""
        connect(chosen, settings, think=think).reply(
            [{"role": "user", "content": "Say hello."}], []
        )
    except Exception as e:
        return False, checkup.reason(e)
    return True, f"{chosen.model} answers. Messages go to {chosen.goes_to}."


def _finds(settings: Settings) -> tuple[bool, str]:
    try:
        chosen, model = search_choice(settings), search_model(settings)
        assert chosen and model
        model.embed_question("Hello", timeout=60)
    except Exception as e:
        return False, checkup.reason(e)
    return True, f"{chosen.model} works. Questions go to {chosen.goes_to}."


def _own_chroma() -> str:
    return "http://chroma:8000" if IN_DOCKER.exists() else "http://localhost:8000"


def _pull(address: str, model: str) -> None:
    """Have Ollama download a model, and show how far it is."""
    shown = -1
    try:
        with httpx.stream(
            "POST", f"{address}/api/pull", json={"model": model}, timeout=600
        ) as response:
            for line in response.iter_lines():
                news = json.loads(line)
                if news.get("error"):
                    print(f"\n  Ollama said: {news['error']}")
                    return
                if total := news.get("total"):
                    done = 100 * news.get("completed", 0) // total
                    if done != shown:
                        print(f"\r  {done:3} percent of {total / 1e9:.1f} GB", end="")
                        shown = done
    except (httpx.HTTPError, ValueError) as e:
        print(f"\n  The download stopped: {type(e).__name__}")
        return
    print("\r  Downloaded." + " " * 20)


def setup() -> int:
    if not os.isatty(0):
        print("This asks questions, so it needs a terminal. With Docker, use:")
        print("docker compose run --rm setup")
        return 1
    return Setup().run()
