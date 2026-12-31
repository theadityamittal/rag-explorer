"""Put the parts together."""

from __future__ import annotations

from typing import TYPE_CHECKING

from slack_bolt.adapter.socket_mode import SocketModeHandler
from slack_sdk import WebClient
from slack_sdk.http_retry.builtin_handlers import RateLimitErrorRetryHandler

from sherpa.agent.loop import Agent
from sherpa.ai import ai_model, backup_choice, first_choice
from sherpa.catch_up import catch_up
from sherpa.jobs import Jobs, Services
from sherpa.scheduler import Scheduler
from sherpa.slack.app import build_app
from sherpa.slack.client import Slack
from sherpa.store import Store, utc_now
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
        model = ai_model(settings, backup_allowed=lambda: self.store.setup().backup_ai)
        backup = backup_choice(settings)
        self.services = Services(
            settings=settings,
            store=self.store,
            slack=Slack(web, self.store),
            agent=Agent(model),
            model=model,
            ai=first_choice(settings),
            backup_ai=backup,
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

    def _each_look(self) -> None:
        self.services.slack.clear_old_notes()
        self._after_reconnecting()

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
        self.worker.stop()
        self.store.close()
