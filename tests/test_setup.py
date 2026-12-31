"""``sherpa setup``, from an empty folder to a working .env, with typed answers."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from sherpa import checkup, setup_command
from sherpa.ai.search_models import search_choice
from sherpa.envfile import change
from sherpa.settings import Settings
from sherpa.setup_command import Setup
from tests.simulator.ai import meaning
from tests.simulator.slack import APP_TOKEN, BOT_TOKEN

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.simulator.world import World


class OllamaWithoutModels:
    """Has nothing until it's told to download it."""

    def __init__(self) -> None:
        self.models: set[str] = set()
        me = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None: ...

            def do_GET(self) -> None:
                self._send(
                    200, {"models": [{"name": f"{m}:latest"} for m in me.models]}
                )

            def do_POST(self) -> None:
                size = int(self.headers["Content-Length"])
                request = json.loads(self.rfile.read(size))
                model = request["model"]
                if self.path == "/api/pull":
                    me.models.add(model)
                    lines = [
                        {"status": "pulling", "total": 10, "completed": n}
                        for n in (2, 10)
                    ]
                    self._send(200, *lines, {"status": "success"})
                elif model not in me.models:
                    self._send(404, {"error": "not found"})
                elif self.path == "/api/embed":
                    found = [meaning(t) for t in request["input"]]
                    self._send(200, {"embeddings": found})
                else:
                    self._send(
                        200, {"message": {"role": "assistant", "content": "Hello."}}
                    )

            def _send(self, status: int, *answers: dict[str, Any]) -> None:
                body = "\n".join(map(json.dumps, answers)).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def ollama(monkeypatch: pytest.MonkeyPatch) -> Iterator[OllamaWithoutModels]:
    simulator = OllamaWithoutModels()
    monkeypatch.setenv("OLLAMA_URL", simulator.url)
    yield simulator
    simulator.server.shutdown()
    simulator.server.server_close()


@pytest.fixture
def folder(tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty folder, next to the stand-in for Slack."""
    monkeypatch.setenv("SLACK_API_URL", world.slack.url)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "new"))
    monkeypatch.setattr(checkup, "check_model", lambda *_: (True, "fine"))
    return tmp_path


def converse(folder: Path, answers: list[str], secrets: list[str]) -> int:
    """Type these. Running out of answers, or leaving some, is a mistake."""
    setup = Setup(
        path=folder / ".env",
        ask=lambda _: answers.pop(0),
        ask_secret=lambda _: secrets.pop(0),
    )
    result = setup.run()
    assert not answers and not secrets
    return result


def read(folder: Path) -> Settings:
    return Settings(_env_file=folder / ".env")  # type: ignore[call-arg]


NEW_LOCAL = [
    *("", "", "y"),  # Ollama, its usual model, download it
    *("", "y"),  # search the same way, download that too
    "",  # Sherpa's own file
    "",  # no backup
]


def test_from_nothing_to_all_on_one_computer(
    folder: Path, ollama: OllamaWithoutModels, capsys: pytest.CaptureFixture[str]
) -> None:
    (folder / ".env.example").write_text(
        "# Notes stay\nAI_PROVIDER=ollama\nAI_THINK=\n"
    )
    assert converse(folder, list(NEW_LOCAL), [APP_TOKEN, BOT_TOKEN]) == 0
    assert ollama.models == {"inkling-2-mini", "embeddinggemma"}
    out = capsys.readouterr().out
    assert "Messages go to this computer" in out and "Ready. Start it" in out
    assert BOT_TOKEN not in out and APP_TOKEN not in out

    text = (folder / ".env").read_text()
    assert text.startswith("# Notes stay\nAI_PROVIDER=ollama\nAI_THINK=off\n")
    assert (folder / ".env").stat().st_mode & 0o777 == 0o600
    settings = read(folder)
    assert settings.slack_bot_token == BOT_TOKEN
    assert settings.ai_model == "inkling-2-mini"

    # Only pressing Enter changes nothing
    assert converse(folder, [""] * 6, []) == 0
    assert (folder / ".env").read_text() == text


def test_a_wrong_token_is_noticed_and_asked_again(
    folder: Path, world: World, ollama: OllamaWithoutModels
) -> None:
    assert not ollama.models
    result = converse(
        folder,
        ["y", *NEW_LOCAL],
        [APP_TOKEN, "xoxb-wrong", BOT_TOKEN],
    )
    assert result == 0
    world.slack.refused.clear()  # that refusal was the point


def test_changing_service_takes_no_key_along(
    folder: Path, world: World, ollama: OllamaWithoutModels
) -> None:
    ollama.models |= {"inkling-2-mini", "embeddinggemma"}
    change(
        folder / ".env",
        {
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_APP_TOKEN": APP_TOKEN,
            "AI_PROVIDER": "openai",
            "AI_MODEL": "theirs",
            "AI_API_KEY": "secret-of-openai",
            "SEARCH_PROVIDER": "off",
        },
    )
    answers = [
        "",  # the same Slack tokens
        *("4", world.ai.url, "simulated"),  # another service
        *("1", ""),  # search on this computer
        *("4", "postgres.example", "n"),  # a database that isn't there, no more tries
        "",  # no backup
    ]
    answers.remove("postgres.example")
    result = converse(folder, answers, ["", "postgresql://a:b#$c@127.0.0.1:9/x"])
    assert result == 1  # the database doesn't answer
    settings = read(folder)
    assert (settings.ai_provider, settings.ai_api_key) == ("compatible", "")
    assert settings.ai_model == "simulated"
    assert settings.search_provider == "ollama"
    assert settings.vector_store_url == "postgresql://a:b#$c@127.0.0.1:9/x"


def test_enter_leaves_a_search_by_words_alone(folder: Path, world: World) -> None:
    change(
        folder / ".env",
        {
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_APP_TOKEN": APP_TOKEN,
            "AI_PROVIDER": "compatible",
            "AI_MODEL": "simulated",
            "AI_BASE_URL": world.ai.url,
        },
    )
    assert converse(folder, [""] * 6, [""]) == 0
    assert search_choice(read(folder)) is None


@pytest.mark.parametrize("value", ["it's", "a b$c#", 'say "hi"', "plain"])
def test_values_come_back_as_they_were(tmp_path: Path, value: str) -> None:
    change(tmp_path / ".env", {"AI_API_KEY": value})
    assert read(tmp_path).ai_api_key == value


def test_in_docker_chroma_starts_along(
    folder: Path, ollama: OllamaWithoutModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not ollama.models
    monkeypatch.setattr(setup_command, "IN_DOCKER", folder)  # it exists
    monkeypatch.setattr(checkup, "check_vector_store", lambda _: (True, "fine"))
    answers = [*NEW_LOCAL[:-2], "2", "", ""]
    assert converse(folder, answers, [APP_TOKEN, BOT_TOKEN]) == 0
    assert "COMPOSE_PROFILES=chroma" in (folder / ".env").read_text()
    assert read(folder).vector_store_url == "http://chroma:8000"

    # and no longer when it isn't used
    assert converse(folder, ["", "", "", "", "1", ""], []) == 0
    assert "COMPOSE_PROFILES=\n" in (folder / ".env").read_text()


def test_leaving_halfway_changes_nothing(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def leave(_: str) -> str:
        raise EOFError

    assert Setup(path=folder / ".env", ask=leave, ask_secret=leave).run() == 1
    assert not (folder / ".env").exists()
    assert "Nothing was changed" in capsys.readouterr().out
