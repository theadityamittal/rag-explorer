"""What Sherpa does in Slack, one method each."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlparse

import httpx
from slack_sdk.errors import SlackApiError, SlackClientError

from sherpa.agent.translate import LANGUAGES
from sherpa.models import Channel, Said
from sherpa.slack import views

if TYPE_CHECKING:
    from collections.abc import Iterator

    from slack_sdk import WebClient
    from slack_sdk.web.chat_stream import ChatStream

    from sherpa.store import Store

logger = logging.getLogger(__name__)

_EVENT = "sherpa_message"  # marks a message so a retry can find it
_NOTE = "working:"  # the start of the key of a note that says it's working


@dataclass(frozen=True)
class SlackUser:
    user_id: str
    name: str = ""
    time_zone: str = "UTC"
    language: str = ""
    is_admin: bool = False
    is_person: bool = True  # not a bot, not a deactivated account
    real_name: str = ""


class Slack:
    """A thin layer over Slack's own client."""

    def __init__(self, web: WebClient, store: Store) -> None:
        self._web = web
        self._store = store

    # --- Messages --------------------------------------------------------------

    def post(
        self,
        *,
        channel: str,
        text: str,
        blocks: list[dict[str, Any]] | None = None,
        thread_ts: str = "",
        key: str = "",
    ) -> str:
        """Post a message. Returns its timestamp, which is its id."""
        options: dict[str, Any] = {"blocks": blocks} if blocks else {}
        if thread_ts:
            options["thread_ts"] = thread_ts
        if key:
            options["metadata"] = _mark(key)
        response = self._web.chat_postMessage(
            channel=channel,
            text=text,
            unfurl_links=False,
            unfurl_media=False,
            **options,
        )
        return str(response["ts"])

    def post_once(
        self,
        *,
        key: str,
        channel: str,
        text: str,
        blocks: list[dict[str, Any]] | None = None,
        thread_ts: str = "",
    ) -> None:
        """Post a message that must not go out twice, even if a try dies halfway."""
        before = self._store.begin_post(key=key, channel_id=channel)
        if before == "sent":
            return
        if before == "sending" and self._find(key, channel, thread_ts):
            self._store.finish_post(key)
            return
        try:
            self.post(
                channel=channel, text=text, blocks=blocks, thread_ts=thread_ts, key=key
            )
        except SlackApiError:
            self._store.forget_post(key)
            raise
        self._store.finish_post(key)

    def _find(self, key: str, channel: str, thread_ts: str) -> str:
        """The timestamp of a message Sherpa posted with this key, if it's there."""
        if thread_ts:
            found = self._web.conversations_replies(
                channel=channel, ts=thread_ts, limit=200, include_all_metadata=True
            )
        else:
            found = self._web.conversations_history(
                channel=channel, limit=50, include_all_metadata=True
            )
        for m in found["messages"]:
            if m.get("metadata", {}).get("event_payload", {}).get("key") == key:
                return str(m["ts"])
        return ""

    def reply(self, *, channel: str, thread_ts: str, key: str) -> Reply:
        """An answer that can show what's being worked on first.

        Slack's own way of showing that only works in a thread.
        """
        if thread_ts:
            return LiveReply(self, self._web, self._store, channel, thread_ts)
        return DirectReply(self, channel, key)

    # --- The note that says an answer is on its way ----------------------------

    def show_working(self, *, key: str, channel: str) -> str:
        """Post the note, or find the one that a try cut short left behind."""
        note = _note_key(key)
        if self._store.begin_post(key=note, channel_id=channel) != "new" and (
            ts := self._find(note, channel, "")
        ):
            return ts
        try:
            return self.post(
                channel=channel,
                text=views.WORKING,
                blocks=views.working(views.WORKING, key),
                key=note,
            )
        except SlackApiError:
            self._store.forget_post(note)
            raise

    def change_working(
        self, *, key: str, channel: str, ts: str, text: str, can_stop: bool = True
    ) -> None:
        self._web.chat_update(
            channel=channel,
            ts=ts,
            text=text,
            blocks=views.working(text, key if can_stop else ""),
            metadata=_mark(_note_key(key)),
        )

    def clear_working(self, *, key: str, channel: str, ts: str = "") -> None:
        """Take the note away. If Slack can't now, it's tried again later."""
        note = _note_key(key)
        if not self._store.is_posting(note):
            return
        try:
            if ts := ts or self._find(note, channel, ""):
                self._web.chat_delete(channel=channel, ts=ts)
        except (SlackClientError, OSError) as e:
            if not _is_gone(e):
                logger.info("Couldn't take the working note away yet: %s", e)
                return
        self._store.forget_post(note)

    def clear_old_notes(self) -> None:
        """Take away what a crash or a hiccup at Slack left on someone's screen."""
        for note, channel in self._store.notes_left_behind(_NOTE):
            self.clear_working(key=note.removeprefix(_NOTE), channel=channel)

    def set_status(self, *, channel: str, thread_ts: str, status: str) -> None:
        """Show or clear "is working". Cosmetic, so a failure is only noted."""
        try:
            self._web.agents_sessions_setStatus(
                channel_id=channel, thread_ts=thread_ts, status=status
            )
        except (SlackClientError, OSError) as e:
            logger.info("Could not set the status to %s: %s", status, e)

    def send_file(
        self,
        *,
        channel: str,
        filename: str,
        content: str,
        title: str,
        thread_ts: str = "",
    ) -> None:
        self._web.files_upload_v2(
            channel=channel,
            filename=filename,
            content=content,
            title=title,
            thread_ts=thread_ts or None,
        )

    # --- People and channels ---------------------------------------------------

    def open_dm(self, user_id: str) -> str:
        response = self._web.conversations_open(users=user_id)
        return str(response["channel"]["id"])

    def user(self, user_id: str) -> SlackUser:
        return _user(self._web.users_info(user=user_id, include_locale=True)["user"])

    def members(self) -> Iterator[SlackUser]:
        for page in self._web.users_list(limit=200):
            for member in page["members"]:
                yield _user(member)

    def channel(self, channel_id: str) -> Channel:
        info = self._web.conversations_info(channel=channel_id)["channel"]
        about = (info.get("purpose") or {}).get("value") or (
            info.get("topic") or {}
        ).get("value")
        return Channel(id=channel_id, name=info["name"], about=(about or "")[:200])

    def join(self, channel_id: str) -> None:
        self._web.conversations_join(channel=channel_id)

    def add_to_channel(self, *, channel: str, user_id: str) -> None:
        """Invite someone. Fine if they're in already."""
        try:
            self._web.conversations_invite(channel=channel, users=user_id)
        except SlackApiError as e:
            error = e.response.get("error")
            if error == "already_in_channel":
                return
            if error != "not_in_channel":
                raise
            self.join(channel)
            self._web.conversations_invite(channel=channel, users=user_id)

    # --- Catching up -----------------------------------------------------------

    def direct_messages(self) -> Iterator[tuple[str, str]]:
        """(channel id, user id) for everyone who has a conversation with Sherpa."""
        for page in self._web.conversations_list(types="im", limit=200):
            for channel in page["channels"]:
                if channel.get("user") and channel["user"] != "USLACKBOT":
                    yield channel["id"], channel["user"]

    def conversation(
        self,
        channel: str,
        *,
        after: datetime | None,
        before: datetime | None,
        limit: int,
    ) -> list[Said]:
        """What was said between two moments, in order. The newest, if it's a lot."""
        found: list[Said] = []
        cursor = ""
        while len(found) < limit:
            page = self._web.conversations_history(
                channel=channel,
                limit=200,
                include_all_metadata=True,
                oldest=f"{after.timestamp():.6f}" if after else None,
                latest=f"{before.timestamp():.6f}" if before else None,
                cursor=cursor or None,
            )
            for m in page["messages"]:
                key = m.get("metadata", {}).get("event_payload", {}).get("key", "")
                if not m.get("text") or key.startswith(_NOTE):
                    continue
                if m.get("subtype") not in (None, "file_share", "bot_message"):
                    continue  # like "Ana joined"
                role = "assistant" if m.get("bot_id") else "user"
                at = datetime.fromtimestamp(float(m["ts"]), UTC)
                found.append(Said(role, m["text"], at))
            cursor = (page.get("response_metadata") or {}).get("next_cursor") or ""
            if not cursor:
                break
        return found[:limit][::-1]

    def last_said(self, channel: str, *, before: str) -> str:
        """The key of the newest message before this one. Empty if it isn't ours."""
        page = self._web.conversations_history(
            channel=channel, latest=before, limit=10, include_all_metadata=True
        )
        for m in page["messages"]:
            key = m.get("metadata", {}).get("event_payload", {}).get("key", "")
            if not key.startswith(_NOTE):
                return str(key)
        return ""

    def messages_since(self, channel: str, ts: str) -> list[dict[str, Any]]:
        """What was written in a conversation after a moment, threads included."""
        found: dict[str, dict[str, Any]] = {}
        for message in self._web.conversations_history(channel=channel, limit=200)[
            "messages"
        ]:
            if _after(message.get("ts"), ts):
                found[message["ts"]] = message
            if _after(message.get("latest_reply"), ts):
                replies = self._web.conversations_replies(
                    channel=channel, ts=message["ts"], oldest=ts or "0", limit=200
                )
                for reply in replies["messages"]:
                    if _after(reply.get("ts"), ts):
                        found[reply["ts"]] = reply
        return [found[key] for key in sorted(found, key=float)]

    # --- Views and files -------------------------------------------------------

    def publish_home(self, user_id: str, view: dict[str, Any]) -> None:
        self._web.views_publish(user_id=user_id, view=view)

    def download(self, address: str, *, max_bytes: int) -> bytes:
        """Fetch a file someone sent. The token only ever goes to Slack's own address."""
        host = urlparse(address).hostname or ""
        if urlparse(address).scheme != "https" or not host.endswith(".slack.com"):
            raise ValueError("not a Slack file")
        headers = {"Authorization": f"Bearer {self._web.token}"}
        with httpx.stream("GET", address, headers=headers, timeout=60) as response:
            response.raise_for_status()
            data = bytearray()
            for part in response.iter_bytes():
                data += part
                if len(data) > max_bytes:
                    break
        return bytes(data)


class Reply(Protocol):
    """An answer to one message, from the first sign of life to the last word."""

    def start(self) -> None: ...

    def show_tool(self, call_id: str, label: str, worked: bool | None) -> None:
        """None while it runs, then whether it worked."""

    def finish(self, *, key: str, text: str, blocks: list[dict[str, Any]]) -> None:
        """Send the answer, once."""

    def close(self) -> None:
        """Whatever happened, stop saying that it's working."""


class DirectReply:
    """In a direct message: a note while it works, then an ordinary message.

    The note is only there to look at. Any trouble with it is noted, and the answer
    goes out all the same.
    """

    def __init__(self, slack: Slack, channel: str, key: str) -> None:
        self._slack = slack
        self._channel = channel
        self._key = key
        self._ts = ""

    def start(self) -> None:
        try:
            self._ts = self._slack.show_working(key=self._key, channel=self._channel)
        except (SlackClientError, OSError) as e:
            logger.info("Couldn't show that it's working: %s", e)

    def show_tool(self, call_id: str, label: str, worked: bool | None) -> None:  # noqa: ARG002
        if not self._ts or worked is not None:
            return
        try:
            self._slack.change_working(
                key=self._key, channel=self._channel, ts=self._ts, text=f"{label}…"
            )
        except (SlackClientError, OSError) as e:
            logger.info("Couldn't show progress: %s", e)

    def finish(self, *, key: str, text: str, blocks: list[dict[str, Any]]) -> None:
        self._slack.post_once(
            key=key,
            channel=self._channel,
            text=text,
            blocks=[*views.markdown(text), *blocks],
        )

    def close(self) -> None:
        self._slack.clear_working(key=self._key, channel=self._channel, ts=self._ts)


class LiveReply:
    """In a thread: each tool as it runs, then the answer in the same message.

    Slack may not offer this everywhere, so any trouble with it falls back to an
    ordinary message.
    """

    def __init__(
        self, slack: Slack, web: WebClient, store: Store, channel: str, thread_ts: str
    ) -> None:
        self._slack = slack
        self._web = web
        self._store = store
        self._channel = channel
        self._thread_ts = thread_ts
        self._stream: ChatStream | None = None
        self._is_usable = True

    def start(self) -> None:
        self._slack.set_status(
            channel=self._channel, thread_ts=self._thread_ts, status="processing"
        )

    def close(self) -> None:
        self._slack.set_status(
            channel=self._channel, thread_ts=self._thread_ts, status="active"
        )

    def show_tool(self, call_id: str, label: str, worked: bool | None) -> None:
        status = {None: "in_progress", True: "complete", False: "error"}[worked]
        chunk = {"type": "task_update", "id": call_id, "title": label, "status": status}
        if not self._is_usable:
            return
        try:
            if self._stream is None:
                self._stream = self._web.chat_stream(
                    channel=self._channel, thread_ts=self._thread_ts
                )
            self._stream.append(chunks=[chunk])
        except (SlackClientError, OSError) as e:
            logger.info("Can't show progress, will post the answer instead: %s", e)
            self._is_usable = False

    def finish(self, *, key: str, text: str, blocks: list[dict[str, Any]]) -> None:
        if self._stream is not None and self._is_usable:
            before = self._store.begin_post(key=key, channel_id=self._channel)
            if before == "new" and self._finish_live(text, blocks, key):
                self._store.finish_post(key)
                return
        self._slack.post_once(
            key=key,
            channel=self._channel,
            thread_ts=self._thread_ts,
            text=text,
            blocks=[*views.markdown(text), *blocks],
        )

    def _finish_live(self, text: str, blocks: list[dict[str, Any]], key: str) -> bool:
        """Put the answer in the live message. False means Slack didn't take it."""
        assert self._stream is not None
        try:
            self._stream.append(chunks=[{"type": "markdown_text", "text": text}])
        except SlackApiError as e:
            logger.info("Couldn't add to the live message: %s", e)
            return False
        # From here the answer is on their screen, so it must not be posted again
        full: dict[str, Any] = {"blocks": blocks, "metadata": _mark(key)}
        for extras in (full, full, {}):  # once more, then without the buttons
            try:
                self._stream.stop(**extras)
                break
            except SlackApiError as e:
                logger.warning("Slack didn't close the live message: %s", e)
        return True


def _mark(key: str) -> dict[str, Any]:
    return {"event_type": _EVENT, "event_payload": {"key": key}}


def _note_key(key: str) -> str:
    return f"{_NOTE}{key}"


def _is_gone(error: Exception) -> bool:
    return (
        isinstance(error, SlackApiError)
        and error.response.get("error") == "message_not_found"
    )


def _after(ts: str | None, other: str) -> bool:
    return bool(ts) and float(ts or 0) > float(other or 0)


def _user(raw: dict[str, Any]) -> SlackUser:
    profile = raw.get("profile", {})
    return SlackUser(
        user_id=raw["id"],
        name=profile.get("display_name")
        or profile.get("real_name")
        or raw.get("real_name")
        or "",
        real_name=profile.get("real_name") or raw.get("real_name") or "",
        time_zone=raw.get("tz") or "UTC",
        language=LANGUAGES.get((raw.get("locale") or "")[:2], ""),
        is_admin=bool(raw.get("is_admin") or raw.get("is_owner")),
        is_person=not (
            raw.get("is_bot") or raw.get("deleted") or raw["id"] == "USLACKBOT"
        ),
    )
