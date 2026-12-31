"""A Slack that only exists in memory, for the terminal demo and the evals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sherpa.slack.client import Slack, SlackUser

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from sherpa.models import Channel, Said
    from sherpa.slack.client import Reply
    from sherpa.store import Store


@dataclass
class Sent:
    channel: str
    text: str
    blocks: list[dict[str, Any]] = field(default_factory=list)
    thread_ts: str = ""


class OfflineSlack(Slack):
    """Remembers what would have been sent, and can print it as it happens."""

    def __init__(
        self,
        store: Store,
        *,
        users: dict[str, SlackUser],
        channels: tuple[Channel, ...] = (),
        show: Callable[[str], None] = lambda _: None,
    ) -> None:
        self._store = store
        self._users = users
        self._channels = {c.id: c for c in channels}
        self._show = show
        self.sent: list[Sent] = []
        self.files: list[Sent] = []
        self.added: list[tuple[str, str]] = []
        self.past: list[Said] = []  # an older conversation

    def post(
        self,
        *,
        channel: str,
        text: str,
        blocks: list[dict[str, Any]] | None = None,
        thread_ts: str = "",
        key: str = "",  # noqa: ARG002
    ) -> str:
        self.sent.append(Sent(channel, text, blocks or [], thread_ts))
        self._show(f"{self._name(channel)}: {text}")
        return f"{1_800_000_000 + len(self.sent)}.000000"

    def _find(self, key: str, channel: str, thread_ts: str) -> str:  # noqa: ARG002
        return ""

    def reply(self, *, channel: str, thread_ts: str, key: str) -> Reply:  # noqa: ARG002
        return _OfflineReply(self, channel, thread_ts, self._show)

    def send_file(
        self,
        *,
        channel: str,
        filename: str,
        content: str,
        title: str,
        thread_ts: str = "",
    ) -> None:
        self.files.append(Sent(channel, content, thread_ts=thread_ts))
        self._show(f"{self._name(channel)}: [{filename}: {title}]")

    def open_dm(self, user_id: str) -> str:
        return f"D{user_id[1:]}"

    def user(self, user_id: str) -> SlackUser:
        return self._users[user_id]

    def members(self) -> Iterator[SlackUser]:
        yield from self._users.values()

    def channel(self, channel_id: str) -> Channel:
        return self._channels[channel_id]

    def join(self, channel_id: str) -> None: ...

    def add_to_channel(self, *, channel: str, user_id: str) -> None:
        self.added.append((channel, user_id))
        self._show(f"  ({user_id} is now in #{self._channels[channel].name})")

    def conversation(self, channel: str, **_: Any) -> list[Said]:  # noqa: ARG002
        return self.past

    def direct_messages(self) -> Iterator[tuple[str, str]]:
        yield from ()

    def publish_home(self, user_id: str, view: dict[str, Any]) -> None: ...

    def _name(self, channel: str) -> str:
        """Who sees it: a person's direct messages, or a channel."""
        if channel in self._channels:
            return f"Sherpa in #{self._channels[channel].name}"
        user = self._users.get(f"U{channel[1:]}")
        return f"Sherpa to {user.name}" if user else "Sherpa"


class _OfflineReply:
    def __init__(
        self,
        slack: OfflineSlack,
        channel: str,
        thread_ts: str,
        show: Callable[[str], None],
    ) -> None:
        self._slack = slack
        self._channel = channel
        self._thread_ts = thread_ts
        self._show = show

    def start(self) -> None: ...

    def close(self) -> None: ...

    def show_tool(self, call_id: str, label: str, worked: bool | None) -> None:  # noqa: ARG002
        if worked is not None:
            self._show(f"  {'✓' if worked else '✗'} {label}")

    def finish(self, *, key: str, text: str, blocks: list[dict[str, Any]]) -> None:
        self._slack.post_once(
            key=key,
            channel=self._channel,
            thread_ts=self._thread_ts,
            text=text,
            blocks=blocks,
        )
