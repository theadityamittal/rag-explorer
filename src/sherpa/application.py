"""Put the parts together."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from slack_bolt.adapter.socket_mode import SocketModeHandler
from slack_sdk import WebClient
from slack_sdk.http_retry.builtin_handlers import RateLimitErrorRetryHandler

from sherpa.agent.loop import Agent
from sherpa.ai import backup_choice
from sherpa.ai.providers import place_of, with_backup
from sherpa.ai.search_models import search_choice, search_model
from sherpa.catch_up import catch_up
from sherpa.jobs import Jobs, Services
from sherpa.looking_after import pulse
from sherpa.places import BACKUP, HERE, SEARCH, VECTORS, Places, Use, use
from sherpa.playbooks import read_folder
from sherpa.plugins import Plugins, read_servers
from sherpa.scheduler import Scheduler
from sherpa.search import Search
from sherpa.slack.app import build_app
from sherpa.slack.client import Slack
from sherpa.store import Store, utc_now
from sherpa.trial import Switch
from sherpa.vectors import check_settings, vector_store
from sherpa.worker import Worker

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from sherpa.settings import Settings


def web_client(settings: Settings) -> WebClient:
    # Only a refusal is safe to try again blindly. The library's own default also
    # repeats a call whose answer got lost, which would post a message twice
    return WebClient(
        token=settings.slack_bot_token,
        base_url=settings.slack_api_url,
        timeout=30,
        retry_handlers=[RateLimitErrorRetryHandler(max_retry_count=2)],
    )


def uses(settings: Settings) -> list[Use]:
    """Everywhere the settings would send something, the first model aside."""
    search_by = search_choice(settings)
    check_settings(settings)
    store = settings.vector_store
    where = place_of(settings.vector_store_url) if store else HERE
    return [
        *use(BACKUP, backup_choice(settings)),
        *use(SEARCH, search_by),
        *([Use(VECTORS, store, where)] if store and search_by else []),
    ]


def search(settings: Settings, store: Store, places: Places) -> Search:
    where = [u.goes_to for u in places.uses if u.name in (SEARCH, VECTORS)]
    return Search(
        store,
        search_model(settings),
        lambda space: vector_store(settings, store, space),
        where=f"{settings.vector_store} {settings.vector_store_url}",
        is_allowed=lambda: all(places.allowed(place) for place in where),
    )


class Application:
    """One running Sherpa."""

    def __init__(
        self,
        settings: Settings,
        *,
        now: Callable[[], datetime] = utc_now,
        ping_seconds: float = 5,
    ) -> None:
        self._now = now
        self.store = Store(settings.database_path, now=now)
        web = web_client(settings)
        self.places = Places(self.store, uses(settings))
        self.switch = Switch(
            settings, self.store, self.places, now=now, on_result=self._tell_of_test
        )
        self.places.start()
        model = with_backup(self.switch, settings, self.places)
        searches = search(settings, self.store, self.places)
        self.plugins = Plugins(
            self.store,
            read_servers(settings.plugins_dir / "plugins.toml", env_file=Path(".env")),
            searches,
        )
        self.services = Services(
            settings=settings,
            store=self.store,
            slack=Slack(web, self.store),
            agent=Agent(model),
            model=model,
            places=self.places,
            search=searches,
            plugins=self.plugins,
            switch=self.switch,
            now=now,
        )
        self.jobs = Jobs(self.services)
        self.worker = Worker(self.store, self.jobs, threads=settings.workers)
        self.scheduler = Scheduler(
            self.store,
            now=now,
            backup_dir=settings.backup_dir,
            wake=self.worker.wake,
            each_look=self._each_look,
        )
        app = build_app(self.services, self.jobs, web=web, wake=self.worker.wake)
        self._web = web
        self._socket = SocketModeHandler(
            app, settings.slack_app_token, ping_interval=ping_seconds
        )
        self._session: str | None = None

    def start(self) -> None:
        self.store.set("team_name", str(self._web.auth_test()["team"]))
        self._socket.connect()
        self._after_reconnecting()
        self.worker.start()
        self.scheduler.start()
        self.plugins.start(self.jobs.look_at_plugins)

    def _each_look(self) -> None:
        self.jobs.look_at_places()
        self.jobs.look_at_search()
        self.switch.look(self.services.search)
        is_connected = bool(self._socket.client.is_connected())
        pulse(self.store, is_connected=is_connected, now=self._now())
        self.services.slack.clear_old_notes()
        read_folder(self.store, self.services.settings.plugins_dir / "playbooks")
        self._after_reconnecting()

    def _tell_of_test(self) -> None:
        self.jobs.add_test_result()
        self.worker.wake()

    def _after_reconnecting(self) -> None:
        """Slack drops what happens between two connections, so look for it.

        The Wi-Fi went, or the laptop slept. Slack also renews connections itself now
        and then, and one look too many does no harm. Once a day it looks anyway.
        """
        session = f"{self._socket.client.session_id()} {self._now():%Y-%m-%d}"
        if session != self._session:
            catch_up(self.store, self.services.slack, now=self._now)
            self._session = session

    def stop(self) -> None:
        """Stop listening, finish what's running, leave the rest for next time."""
        self._socket.close()
        self.scheduler.stop()
        self.switch.stop()
        self.worker.stop()
        self.plugins.stop()
        self.store.close()
