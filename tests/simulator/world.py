"""A whole workspace with Sherpa running in it."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

from sherpa.application import Application
from sherpa.knowledge.website import read_website
from sherpa.settings import Settings
from tests.simulator.ai import AISimulator, rules
from tests.simulator.slack import APP_TOKEN, BOT_TOKEN, SlackSimulator
from tests.simulator.website import FOOD_SHELF, WebsiteSimulator

if TYPE_CHECKING:
    from pathlib import Path

    from sherpa.models import Slot
    from tests.simulator.ai import Brain
    from tests.simulator.slack import Message

COORDINATOR = "UDANA"
START = datetime(2027, 1, 5, 18, 0, tzinfo=UTC)  # a Tuesday, 10 AM in Los Angeles


class Clock:
    """The time, which only moves when told to."""

    def __init__(self, moment: datetime = START) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def forward(self, **units: float) -> None:
        self.moment += timedelta(**units)


def elsewhere(ai: AISimulator) -> str:
    """The same simulator under an address that Sherpa takes for another company's."""
    return ai.url.replace("127.0.0.1", "127.1")


class World:
    """Slack, an AI service, a website and Sherpa, wired together.

    Sherpa here is the real application with its own threads. Only the addresses it
    talks to, and its clock, are different.
    """

    def __init__(
        self,
        folder: Path,
        *,
        brain: Brain = rules,
        by_meaning: bool = False,
        **settings: Any,
    ) -> None:
        self.clock = Clock()
        self.slack = SlackSimulator()
        self.slack.time = self.clock().timestamp()
        self.ai = AISimulator(brain)
        self.website = WebsiteSimulator(dict(FOOD_SHELF))
        self.settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            slack_bot_token=BOT_TOKEN,
            slack_app_token=APP_TOKEN,
            slack_api_url=self.slack.url,
            **{
                "ai_provider": "compatible",
                "ai_base_url": self.ai.url,
                "ai_model": "simulated",
                "data_dir": folder,
                **(
                    {
                        "search_provider": "compatible",
                        "search_model": "small",
                        "search_base_url": self.ai.url,
                    }
                    if by_meaning
                    else {}
                ),
                **settings,
            },
        )
        self.slack.add_user(COORDINATOR, "Dana", admin=True)
        self.slack.add_user("UOLD", "Olga")
        self.slack.add_channel("CGREET", "greeters", "Front desk shifts")
        self.slack.add_channel("CWARE", "warehouse", "Deliveries and stocking")
        self.sherpa = self.build()

    def build(self) -> Application:
        sherpa = Application(self.settings, now=self.clock, ping_seconds=0.2)
        sherpa.services.read_site = partial(read_website, allow_private=True, pause=0)
        return sherpa

    def __enter__(self) -> World:
        self.sherpa.start()
        return self

    def __exit__(self, *_: Any) -> None:
        # Slack's library takes three seconds to close a socket. Restarts in the tests
        # wait for it, the end of a test doesn't
        client = self.sherpa._socket.client
        client.auto_reconnect_enabled = False
        threading.Thread(target=client.close, daemon=True).start()
        self.sherpa.scheduler.stop()
        self.sherpa.switch.stop()
        self.sherpa.worker.stop()
        self.sherpa.store.close()
        self.slack.close()
        self.ai.close()
        self.website.close()

    # --- Time ------------------------------------------------------------------

    def pass_time(self, **units: float) -> None:
        """Move the clock and let the scheduler look."""
        self.clock.forward(**units)
        self.slack.time = max(self.slack.time, self.clock().timestamp())
        self.sherpa.scheduler.look()
        self.settle()

    def settle(self, seconds: float = 20) -> None:
        """Wait until the inbox is empty, retries included."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            open_jobs = [
                j
                for j in self.sherpa.store.recent_jobs(10_000)
                if j["status"] in ("waiting", "running")
            ]
            if not open_jobs:
                return
            if all(j["status"] == "waiting" for j in open_jobs):
                first = {j["user_id"]: j["not_before"] for j in open_jobs}  # the oldest
                soonest = min(datetime.fromisoformat(m) for m in first.values())
                if soonest > self.clock():  # waiting to try again
                    self.clock.moment = soonest
                self.sherpa.worker.wake()
            time.sleep(0.01)
        raise AssertionError(f"still busy: {[dict(j) for j in open_jobs]}")

    def restart(self) -> None:
        self.sherpa.stop()
        self.sherpa = self.build()
        self.sherpa.start()
        self.settle()

    # --- People ----------------------------------------------------------------

    def set_up(self, **values: Any) -> None:
        """The coordinator fills in the setup form."""
        self.slack.open_home(COORDINATOR)
        self.slack.press(COORDINATOR, "open_setup")
        view = self.slack.last_view(COORDINATOR)
        tuesday = self.clock() + timedelta(days=7, hours=7)
        answers = {
            "organization": "Riverside Food Shelf",
            "website": self.website.url,
            "channels": ["CGREET", "CWARE"],
            "slot_new0": int(tuesday.timestamp()),
            "slot_new1": int((tuesday + timedelta(days=2)).timestamp()),
            "place": "210 Mill Street",
            "capacity": "2",
        }
        self.slack.submit(COORDINATOR, view, {**answers, **values})
        self.settle()

    def join(self, user_id: str, name: str) -> None:
        self.slack.join(user_id, name)
        self.settle()

    def ask(self, user_id: str, text: str, **options: Any) -> Message:
        """Write something and return the last thing Sherpa wrote back."""
        self.slack.say(user_id, text, **options)
        self.settle()
        return self.slack.seen_by(user_id)[-1]

    def onboard(self, user_id: str, name: str) -> None:
        """Greeted, with a plan."""
        self.join(user_id, name)
        self.ask(user_id, "I'm joining as a greeter")

    def booking(self, user_id: str) -> Slot | None:
        return self.sherpa.store.booking(user_id)

    def check(self) -> None:
        """What must be true after any scenario."""
        assert not self.slack.refused, self.slack.refused
        assert not self.ai.complaints, self.ai.complaints
        assert all(s < 3 for s in self.slack.slow_acks)
        keys = [
            m.metadata["event_payload"]["key"]
            for m in self.slack.messages
            if m.metadata
        ]
        assert len(keys) == len(set(keys)), "something was posted twice"
        assert not [k for k in keys if k.startswith("working:")], "a note was left"
        last = {(c, t): s for c, t, s in self.slack.statuses}
        assert set(last.values()) <= {"active"}, "still says it's working"
