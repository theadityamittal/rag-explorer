"""The real command, killed without warning."""

from __future__ import annotations

import os
import random
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

from sherpa.demo import SETUP, fill
from sherpa.store import Store, utc_now
from tests.simulator.ai import AISimulator, rules
from tests.simulator.slack import APP_TOKEN, BOT_TOKEN, SlackSimulator

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class Process:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.slack = SlackSimulator()
        self.slack.time = time.time()
        self.ai = AISimulator(rules)
        self.slack.add_user("UDANA", "Dana", admin=True)
        for channel in SETUP.channels:
            self.slack.add_channel(channel.id, channel.name)
        store = Store(folder / "sherpa.db")
        fill(store, now=utc_now())
        store.set("set_up_at", utc_now().isoformat())
        self.store = store
        self.child: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        clean = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        self.child = subprocess.Popen(
            [sys.executable, "-m", "sherpa", "run"],
            cwd=self.folder,
            env={
                **clean,
                "SLACK_BOT_TOKEN": BOT_TOKEN,
                "SLACK_APP_TOKEN": APP_TOKEN,
                "SLACK_API_URL": self.slack.url,
                "AI_BASE_URL": self.ai.url,
                "AI_PROVIDER": "compatible",
                "AI_MODEL": "simulated",
                "DATA_DIR": str(self.folder),
            },
            stderr=(self.folder / "log.txt").open("ab"),
        )
        self.wait_for(lambda: self.slack.is_connected)

    def wait_for(self, happened: object, seconds: float = 40) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if happened():  # type: ignore[operator]
                return
            time.sleep(0.02)
        raise AssertionError((self.folder / "log.txt").read_text()[-3000:])

    def is_idle(self) -> bool:
        rows = self.store.recent_jobs(1000)
        return all(r["status"] not in ("waiting", "running") for r in rows)

    def close(self) -> None:
        if self.child and self.child.poll() is None:
            self.child.kill()
            self.child.wait()
        self.slack.close()
        self.ai.close()


@pytest.fixture
def process(tmp_path: Path) -> Iterator[Process]:
    p = Process(tmp_path)
    yield p
    p.close()


def test_it_starts_answers_and_stops_politely(process: Process) -> None:
    process.start()
    assert process.child
    process.slack.join("UANA", "Ana")
    process.wait_for(lambda: process.slack.seen_by("UANA"))
    process.slack.say("UANA", "Where can I park?")
    process.wait_for(lambda: "library" in process.slack.seen_by("UANA")[-1].text)
    assert "library" in process.slack.seen_by("UANA")[-1].text

    second = subprocess.run(
        [sys.executable, "-m", "sherpa"],
        cwd=process.folder,
        env={
            **os.environ,
            "SLACK_BOT_TOKEN": BOT_TOKEN,
            "SLACK_APP_TOKEN": APP_TOKEN,
            "DATA_DIR": str(process.folder),
        },
        capture_output=True,
        check=False,
    )
    assert b"already running" in second.stdout

    process.child.send_signal(signal.SIGTERM)
    assert process.child.wait(timeout=40) == 0
    log = (process.folder / "log.txt").read_text()
    assert "Where can I park" not in log, "message text must not be logged"


@pytest.mark.slow
def test_killed_again_and_again(process: Process) -> None:
    """Pull the plug eight times while three people are writing."""
    chance = random.Random(3)
    process.ai.delay = 0.05
    process.start()
    people = ["UANA", "UBEN", "UCAT"]
    for user in people:
        process.slack.join(user, user.title())
    asked = [
        process.slack.say(u, "I'm joining as a greeter", deliver=False) for u in people
    ]
    lines = ["What's next", "Where can I park?", "Add me to the drivers channel"]
    for _ in range(8):
        for user in people:
            asked.append(process.slack.say(user, chance.choice(lines), deliver=False))
            process.slack.deliver(asked[-1], wait=False)
        time.sleep(chance.uniform(0.05, 1.2))
        assert process.child
        process.child.kill()
        process.child.wait()
        process.slack.disconnect()
        process.start()
    process.wait_for(process.is_idle)

    for message in asked:
        key = f"reply:message:{message.channel}:{message.ts}"
        found = [
            m
            for m in process.slack.messages
            if m.metadata.get("event_payload", {}).get("key") == key
        ]
        assert len(found) == 1, (message.text, len(found))
    for user in people:
        finished = [
            a
            for row in process.store.recent_jobs(1000)
            if row["user_id"] == user
            for a in process.store.actions(row["id"])
            if a.tool == "complete_step" and "error" not in (a.result or {})
        ]
        steps = process.store.steps(user)
        # The tool leaves a note, joining the channel ticks its step without one
        done = sum(s.state == "done" and s.note == "done" for s in steps)
        assert done == len(finished), "a step was finished twice, or not at all"
