"""A Slack workspace on this computer.

It speaks Slack's Web API over HTTP and Socket Mode over a WebSocket. Methods check
the token, the permissions in Sherpa's own manifest and the shape of blocks, so a
forgotten permission fails here first.

What it can't show is whether Slack itself behaves as its documentation says.
"""

from __future__ import annotations

import base64
import contextlib
import faulthandler
import hashlib
import itertools
import json
import socket
import struct
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlparse

from slack_sdk.models.blocks import Block

BOT = "USHERPA"
BOT_TOKEN = "xoxb-simulated"
APP_TOKEN = "xapp-simulated"

# What each method needs, from docs.slack.dev
SCOPES = {
    "agents.sessions.setStatus": "chat:write",
    "auth.test": "",
    "apps.connections.open": "",
    "chat.appendStream": "chat:write",
    "chat.delete": "chat:write",
    "chat.postMessage": "chat:write",
    "chat.startStream": "chat:write",
    "chat.stopStream": "chat:write",
    "chat.update": "chat:write",
    "conversations.history": "im:history",
    "conversations.info": "channels:read",
    "conversations.invite": "channels:write.invites",
    "conversations.join": "channels:join",
    "conversations.list": "im:read",
    "conversations.open": "im:write",
    "conversations.replies": "im:history",
    "files.completeUploadExternal": "files:write",
    "files.getUploadURLExternal": "files:write",
    "users.info": "users:read",
    "users.list": "users:read",
    "views.open": "",
    "views.publish": "",
}


# Refusals that are part of normal use
_ORDINARY = (
    "already_in_channel",
    "expired_trigger_id",
    "message_not_in_streaming_state",
)


class SlackError(Exception):
    """An answer with ok: false."""


@dataclass
class Message:
    channel: str
    user: str
    text: str
    ts: str
    thread_ts: str = ""
    blocks: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    tasks: list[dict[str, Any]] = field(default_factory=list)
    files: list[dict[str, Any]] = field(default_factory=list)
    is_streaming: bool = False

    def as_slack(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "message",
            "user": self.user,
            "text": self.text,
            "ts": self.ts,
            "blocks": self.blocks,
        }
        if self.user == BOT:
            out["bot_id"] = "BSHERPA"
        if self.thread_ts:
            out["thread_ts"] = self.thread_ts
        if self.metadata:
            out["metadata"] = self.metadata
        if self.files:
            out["files"] = self.files
            out["subtype"] = "file_share"
        return out


def _is_note(message: Message) -> bool:
    key = message.metadata.get("event_payload", {}).get("key", "")
    return key.startswith("working:")


class SlackSimulator:
    """The workspace, its people, and what they can do."""

    def __init__(self) -> None:
        manifest = json.loads(files("sherpa").joinpath("manifest.json").read_text())
        self.scopes = set(manifest["oauth_config"]["scopes"]["bot"])
        self.events = set(manifest["settings"]["event_subscriptions"]["bot_events"])
        self.users: dict[str, dict[str, Any]] = {}
        self.channels: dict[str, dict[str, Any]] = {}
        self.members: dict[str, set[str]] = defaultdict(set)
        self.ims: dict[str, str] = {}
        self.messages: list[Message] = []
        self.homes: dict[str, dict[str, Any]] = {}
        self.views: list[tuple[str, dict[str, Any]]] = []
        self.uploads: dict[str, dict[str, Any]] = {}
        self.statuses: list[tuple[str, str, str]] = []
        self.notes: list[tuple[str, str]] = []  # "Working on it" and the like
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.faults: dict[str, list[str]] = defaultdict(list)
        self.refused: list[tuple[str, str]] = []
        self.slow_acks: list[float] = []
        self.supports_streaming = True
        self.time = 1_800_000_000.0
        self._lock = threading.RLock()
        self._counter = itertools.count(1)
        self._sockets: list[socket.socket] = []
        self._acks: dict[str, _Answer] = {}
        self._triggers: dict[str, str] = {}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        threading.Thread(
            target=self._server.serve_forever, args=(0.02,), daemon=True
        ).start()

    # --- Setting the scene -----------------------------------------------------

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/api/"

    def close(self) -> None:
        self.disconnect()
        self._server.shutdown()
        self._server.server_close()

    def add_user(
        self, user_id: str, name: str, *, admin: bool = False, **extra: Any
    ) -> None:
        self.users[user_id] = {
            "id": user_id,
            "tz": "America/Los_Angeles",
            "is_admin": admin,
            "is_bot": False,
            "deleted": False,
            "profile": {"display_name": name, "real_name": name},
            **extra,
        }

    def add_channel(self, channel_id: str, name: str, purpose: str = "") -> None:
        self.channels[channel_id] = {
            "id": channel_id,
            "name": name,
            "purpose": {"value": purpose},
            "topic": {"value": ""},
        }

    def fail(self, method: str, *faults: str) -> None:
        """Queue trouble for the next calls to a method.

        "ratelimited", "http_500", an error name, "lost_answer" (it happened, but the
        answer never arrived), or "ok" to let one through.
        """
        self.faults[method] += faults

    def _ts(self) -> str:
        with self._lock:
            self.time += 1
            return f"{self.time:.0f}.{next(self._counter):06d}"

    # --- What people do --------------------------------------------------------

    def im(self, user_id: str) -> str:
        return self.ims.setdefault(user_id, f"D{user_id[1:]}")

    def say(
        self,
        user_id: str,
        text: str,
        *,
        thread_ts: str = "",
        channel: str = "",
        files: list[dict[str, Any]] | None = None,
        deliver: bool = True,
    ) -> Message:
        """Someone writes. With deliver=False only Slack knows, as when Sherpa is off."""
        channel = channel or self.im(user_id)
        message = Message(
            channel, user_id, text, self._ts(), thread_ts, files=files or []
        )
        self.messages.append(message)
        if deliver:
            self.deliver(message)
        return message

    def deliver(self, message: Message, *, wait: bool = True) -> None:
        """Send the event for a message, or send it again."""
        event = {**message.as_slack(), "channel": message.channel}
        if message.channel.startswith("D"):
            self.send_event({**event, "channel_type": "im"}, wait=wait)
        elif f"<@{BOT}>" in message.text:
            self.send_event({**event, "type": "app_mention"}, wait=wait)

    def join(self, user_id: str, name: str, *, deliver: bool = True, **x: Any) -> None:
        self.add_user(user_id, name, **x)
        if deliver:
            self.send_event({"type": "team_join", "user": self.users[user_id]})

    def open_home(self, user_id: str, tab: str = "home") -> dict[str, Any]:
        self.homes.pop(user_id, None)
        self.send_event(
            {
                "type": "app_home_opened",
                "user": user_id,
                "channel": self.im(user_id),
                "tab": tab,
            }
        )
        return self.homes.get(user_id, {})

    def press(
        self,
        user_id: str,
        action_id: str,
        *,
        message: Message | None = None,
        value: str | None = None,
        repeat: bool = False,
        untick: tuple[str, ...] = (),
    ) -> None:
        """Press a button that's really there, in a message or on the Home tab.

        Boxes in the message are ticked as they were sent, apart from ``untick``.
        """
        blocks = message.blocks if message else self.homes[user_id]["blocks"]
        element = next(
            (
                e
                for e in _elements(blocks)
                if e.get("action_id") == action_id and value in (None, e.get("value"))
            ),
            None,
        )
        assert element, f"there's no {action_id} button here"
        value = element.get("value", "")
        body = self._interaction(user_id, "block_actions") | {
            "actions": [
                {
                    "type": element["type"],
                    "action_id": action_id,
                    "block_id": "b",
                    "value": value,
                    "action_ts": self._ts(),
                }
            ]
        }
        if message:
            body["channel"] = {"id": message.channel}
            body["message"] = message.as_slack()
            body["state"] = {
                "values": {
                    block["block_id"]: {
                        e["action_id"]: {
                            "type": "checkboxes",
                            "selected_options": [
                                o
                                for o in e.get("initial_options", [])
                                if o["value"] not in untick
                            ],
                        }
                        for e in block["elements"]
                        if e["type"] == "checkboxes"
                    }
                    for block in blocks
                    if block["type"] == "actions" and "block_id" in block
                }
            }
            body["container"] = {"type": "message", "channel_id": message.channel}
        else:
            body["container"] = {"type": "view"}
        for _ in range(2 if repeat else 1):
            self._send_envelope("interactive", body)

    def last_view(self, user_id: str) -> dict[str, Any]:
        return next(v for u, v in reversed(self.views) if u == user_id)

    def submit(
        self, user_id: str, view: dict[str, Any], values: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Fill in the form that's open. Fields left out keep what they showed."""
        values = dict(values)
        state: dict[str, Any] = {}
        for block in view["blocks"]:
            if block["type"] != "input":
                continue
            name = block["block_id"]
            element = block["element"]
            answer = _initial(element)
            if name in values:
                answer = {_VALUE_KEYS[element["type"]]: values.pop(name)}
            state[name] = {"value": {"type": element["type"], **answer}}
        assert not values, f"the form has no {list(values)}"
        for block in view["blocks"]:
            if block.get("optional") is False:
                filled = [
                    v
                    for k, v in state[block["block_id"]]["value"].items()
                    if k != "type"
                ]
                assert filled and filled[0], f"{block['block_id']} is required"
        body = self._interaction(user_id, "view_submission") | {
            "view": {
                "id": view.setdefault("id", f"V{next(self._counter)}"),
                "type": "modal",
                "callback_id": view["callback_id"],
                "private_metadata": view.get("private_metadata", ""),
                "state": {"values": state},
            }
        }
        return self._send_envelope("interactive", body)

    def stop_agent(self, user_id: str, thread_ts: str) -> None:
        self.send_event(
            {
                "type": "agent_session_stopped",
                "channel": self.im(user_id),
                "user": user_id,
                "thread_ts": thread_ts,
                "streaming_message_ts": [],
            }
        )

    # --- What people see -------------------------------------------------------

    def seen_by(self, user_id: str) -> list[Message]:
        """What Sherpa has written to someone directly."""
        channel = self.im(user_id)
        return [m for m in self.messages if m.channel == channel and m.user == BOT]

    def in_channel(self, channel: str) -> list[Message]:
        return [m for m in self.messages if m.channel == channel and m.user == BOT]

    # --- Socket Mode -----------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return bool(self._sockets)

    def disconnect(self) -> None:
        for sock in list(self._sockets):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        self._sockets.clear()

    def send_event(self, event: dict[str, Any], *, wait: bool = True) -> None:
        name = event["type"] + (".im" if event.get("channel_type") == "im" else "")
        assert name in self.events, f"the manifest doesn't subscribe to {name}"
        self._send_envelope(
            "events_api",
            {
                "type": "event_callback",
                "team_id": "T1",
                "api_app_id": "A1",
                "event_id": f"Ev{next(self._counter)}",
                "event_time": int(self.time),
                "authorizations": [{"team_id": "T1", "user_id": BOT, "is_bot": True}],
                "event": {"event_ts": self._ts(), **event},
            },
            wait=wait,
        )

    def _interaction(self, user_id: str, kind: str) -> dict[str, Any]:
        trigger = f"trigger-{next(self._counter)}"
        self._triggers[trigger] = user_id
        return {
            "type": kind,
            "team": {"id": "T1"},
            "user": {"id": user_id},
            "api_app_id": "A1",
            "trigger_id": trigger,
        }

    def _send_envelope(
        self, kind: str, payload: dict[str, Any], *, wait: bool = True
    ) -> dict[str, Any] | None:
        """Send and wait for the answer, which has to come within three seconds."""
        envelope_id = f"env-{next(self._counter)}"
        answer = _Answer()
        self._acks[envelope_id] = answer
        data = json.dumps(
            {
                "type": kind,
                "envelope_id": envelope_id,
                "payload": payload,
                "accepts_response_payload": True,
            }
        )
        if not self._sockets:
            return None  # nobody's listening: Slack doesn't keep it
        started = time.monotonic()
        with self._lock:
            _send_frame(self._sockets[-1], data.encode())
        if not wait:
            return None
        if not answer.wait(3):
            faulthandler.dump_traceback(sys.__stderr__)  # what was everyone doing?
            raise AssertionError(f"no answer to {kind} within 3 seconds")
        self.slow_acks.append(time.monotonic() - started)
        return answer.payload

    def _serve_socket(self, sock: socket.socket) -> None:
        self._sockets.append(sock)
        _send_frame(sock, json.dumps({"type": "hello"}).encode())
        try:
            while True:
                opcode, data = _read_frame(sock)
                if opcode == 8:
                    break
                if opcode == 9:
                    with self._lock:
                        _send_frame(sock, data, opcode=10)
                elif opcode == 1 and data:
                    message = json.loads(data)
                    answer = self._acks.get(message.get("envelope_id", ""))
                    if answer:
                        answer.payload = message.get("payload")
                        answer.set()
        except (OSError, ConnectionError, struct.error):
            pass
        finally:
            if sock in self._sockets:
                self._sockets.remove(sock)

    # --- Web API ---------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        simulator = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None: ...

            def do_GET(self) -> None:
                if self.path.startswith("/socket"):
                    key = self.headers["Sec-WebSocket-Key"]
                    digest = hashlib.sha1(
                        (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
                    ).digest()
                    self.wfile.write(
                        b"HTTP/1.1 101 Switching Protocols\r\n"
                        b"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                        b"Sec-WebSocket-Accept: "
                        + base64.b64encode(digest)
                        + b"\r\n\r\n"
                    )
                    self.wfile.flush()
                    simulator._serve_socket(self.connection)
                    self.close_connection = True

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(size)
                if self.path.startswith("/upload/"):
                    name = self.path.rsplit("/", 1)[-1]
                    simulator.uploads[name]["content"] = raw.decode("utf-8", "replace")
                    self._answer(200, b"OK")
                    return
                method = urlparse(self.path).path.removeprefix("/api/")
                kind = self.headers.get("Content-Type", "")
                if "json" in kind:
                    args = json.loads(raw or b"{}")
                else:
                    args = {k: v[0] for k, v in parse_qs(raw.decode()).items()}
                    for name in ("blocks", "metadata", "view", "files", "chunks"):
                        if isinstance(args.get(name), str):
                            args[name] = json.loads(args[name])
                token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                simulator._respond(self, method, args, token or args.get("token", ""))

            def _answer(self, status: int, body: bytes, **headers: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def _respond(
        self, http: Any, method: str, args: dict[str, Any], token: str
    ) -> None:
        with self._lock:
            self.calls.append((method, args))
            fault = self.faults[method].pop(0) if self.faults[method] else "ok"
        if fault == "ratelimited":
            http._answer(429, b'{"ok":false,"error":"ratelimited"}', Retry_After="1")
            return
        if fault == "http_500":
            http._answer(500, b"")
            return
        if fault == "lost_answer":
            self._run(method, args)
            http.connection.shutdown(socket.SHUT_RDWR)
            return
        try:
            if fault != "ok":
                raise SlackError(fault)
            wanted = APP_TOKEN if method == "apps.connections.open" else BOT_TOKEN
            if token != wanted:
                raise SlackError("invalid_auth")
            if method not in SCOPES:
                raise SlackError("unknown_method")
            if SCOPES[method] and SCOPES[method] not in self.scopes:
                raise SlackError("missing_scope")
            result = {"ok": True, **(self._run(method, args) or {})}
        except SlackError as e:
            if fault == "ok" and str(e) not in _ORDINARY:
                self.refused.append((method, str(e)))
            result = {"ok": False, "error": str(e)}
        except Exception as e:  # a bug here must not look like Slack
            self.refused.append((method, f"{type(e).__name__}: {e}"))
            result = {"ok": False, "error": "simulator_failed"}
        http._answer(
            200,
            json.dumps(result).encode(),
            x_oauth_scopes=",".join(sorted(self.scopes)),
        )

    def _run(self, method: str, args: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            return getattr(self, "api_" + method.replace(".", "_"))(args)

    def _message(self, channel: str, ts: str) -> Message:
        for m in self.messages:
            if m.channel == channel and m.ts == ts:
                return m
        raise SlackError("message_not_found")

    def _check_channel(self, channel: str) -> None:
        if channel in self.channels:
            if BOT not in self.members[channel]:
                raise SlackError("not_in_channel")
        elif channel not in self.ims.values():
            raise SlackError("channel_not_found")

    def api_auth_test(self, args: Any) -> dict[str, Any]:
        return {
            "team": "Test Workspace",
            "team_id": "T1",
            "user_id": BOT,
            "bot_id": "B",
        }

    def api_apps_connections_open(self, args: Any) -> dict[str, Any]:
        return {"url": f"ws://127.0.0.1:{self._server.server_port}/socket"}

    def api_chat_postMessage(self, args: Any) -> dict[str, Any]:
        self._check_channel(args["channel"])
        if not args.get("text") and not args.get("blocks"):
            raise SlackError("no_text")
        blocks = args.get("blocks") or []
        check_blocks(blocks)
        message = Message(
            args["channel"],
            BOT,
            args.get("text", ""),
            self._ts(),
            args.get("thread_ts", ""),
            blocks,
            args.get("metadata") or {},
        )
        self.messages.append(message)
        if _is_note(message):
            self.notes.append((message.channel, message.text))
        return {"ts": message.ts, "channel": message.channel}

    def api_chat_update(self, args: Any) -> dict[str, Any]:
        message = self._message(args["channel"], args["ts"])
        check_blocks(args.get("blocks") or [])
        message.text = args.get("text", "")
        message.blocks = args.get("blocks") or []
        message.metadata = args.get("metadata") or {}
        self.notes.append((message.channel, message.text))
        return {"ts": message.ts, "channel": message.channel}

    def api_chat_delete(self, args: Any) -> dict[str, Any]:
        self.messages.remove(self._message(args["channel"], args["ts"]))
        return {}

    def api_chat_startStream(self, args: Any) -> dict[str, Any]:
        if not self.supports_streaming:
            raise SlackError("feature_disabled")
        self._check_channel(args["channel"])
        if not args.get("thread_ts"):
            raise SlackError("invalid_thread_ts")
        message = Message(
            args["channel"], BOT, "", self._ts(), args["thread_ts"], is_streaming=True
        )
        self.messages.append(message)
        self._append(message, args)
        return {"ts": message.ts}

    def api_chat_appendStream(self, args: Any) -> dict[str, Any]:
        self._append(self._message(args["channel"], args["ts"]), args)
        return {}

    def api_chat_stopStream(self, args: Any) -> dict[str, Any]:
        message = self._message(args["channel"], args["ts"])
        self._append(message, args)
        blocks = args.get("blocks") or []
        check_blocks(blocks)
        message.blocks = blocks
        message.metadata = args.get("metadata") or {}
        message.is_streaming = False
        return {}

    def _append(self, message: Message, args: dict[str, Any]) -> None:
        if not message.is_streaming:
            raise SlackError("message_not_in_streaming_state")
        if args.get("markdown_text") and args.get("chunks"):
            raise SlackError("cannot_provide_both_markdown_text_and_chunks")
        message.text += args.get("markdown_text") or ""
        for chunk in args.get("chunks") or []:
            if chunk["type"] == "markdown_text":
                message.text += chunk["text"]
            elif chunk["type"] == "task_update":
                states = ("pending", "in_progress", "complete", "error")
                if chunk["status"] not in states:
                    raise SlackError("invalid_chunks")
                message.tasks.append(chunk)
            else:
                raise SlackError("invalid_chunks")
        if len(message.text) > 12_000:
            raise SlackError("msg_too_long")

    def api_agents_sessions_setStatus(self, args: Any) -> dict[str, Any]:
        if args["status"] not in ("active", "processing", "suspended", "closed"):
            raise SlackError("invalid_status")
        if not args.get("thread_ts"):
            raise SlackError("thread_ts_required")
        self.statuses.append((args["channel_id"], args["thread_ts"], args["status"]))
        return {}

    def api_conversations_open(self, args: Any) -> dict[str, Any]:
        user = self.users.get(args["users"])
        if user is None:
            raise SlackError("user_not_found")
        if user["deleted"]:
            raise SlackError("user_disabled")
        return {"channel": {"id": self.im(args["users"])}}

    def api_conversations_list(self, args: Any) -> dict[str, Any]:
        found = [{"id": c, "user": u} for u, c in self.ims.items()]
        return {"channels": found, "response_metadata": {"next_cursor": ""}}

    def api_conversations_history(self, args: Any) -> dict[str, Any]:
        found = []
        for m in self.messages:
            if m.channel != args["channel"] or m.thread_ts:
                continue
            replies = [x for x in self.messages if x.thread_ts == m.ts]
            item = self._visible(m, args)
            if replies:
                item |= {
                    "reply_count": len(replies),
                    "latest_reply": replies[-1].ts,
                    "thread_ts": m.ts,
                }
            after, before = float(args.get("oldest", 0)), args.get("latest")
            if float(m.ts) > after and (not before or float(m.ts) < float(before)):
                found.append(item)
        start, limit = int(args.get("cursor") or 0), int(args.get("limit", 100))
        rest = found[::-1][start:]
        more = str(start + limit) if len(rest) > limit else ""
        return {
            "messages": rest[:limit],
            "response_metadata": {"next_cursor": more},
        }

    def api_conversations_replies(self, args: Any) -> dict[str, Any]:
        found = [
            self._visible(m, args)
            for m in self.messages
            if m.channel == args["channel"]
            and args["ts"] in (m.ts, m.thread_ts)
            and (m.ts == args["ts"] or float(m.ts) >= float(args.get("oldest", 0)))
        ]
        if not found:
            raise SlackError("thread_not_found")
        return {"messages": found}

    @staticmethod
    def _visible(message: Message, args: dict[str, Any]) -> dict[str, Any]:
        item = message.as_slack()
        if str(args.get("include_all_metadata", "")).lower() not in ("1", "true"):
            item.pop("metadata", None)
        return item

    def api_conversations_info(self, args: Any) -> dict[str, Any]:
        if args["channel"] not in self.channels:
            raise SlackError("channel_not_found")
        return {"channel": self.channels[args["channel"]]}

    def api_conversations_join(self, args: Any) -> dict[str, Any]:
        if args["channel"] not in self.channels:
            raise SlackError("channel_not_found")
        self.members[args["channel"]].add(BOT)
        return {}

    def api_conversations_invite(self, args: Any) -> dict[str, Any]:
        channel, user = args["channel"], args["users"]
        if BOT not in self.members[channel]:
            raise SlackError("not_in_channel")
        if user in self.members[channel]:
            raise SlackError("already_in_channel")
        self.members[channel].add(user)
        return {}

    def api_users_info(self, args: Any) -> dict[str, Any]:
        if args["user"] not in self.users:
            raise SlackError("user_not_found")
        return {"user": self.users[args["user"]]}

    def api_users_list(self, args: Any) -> dict[str, Any]:
        """Two people a page, so paging is always exercised."""
        everyone = list(self.users.values())
        start = int(args.get("cursor") or 0)
        after = start + 2
        cursor = str(after) if after < len(everyone) else ""
        return {
            "members": everyone[start:after],
            "response_metadata": {"next_cursor": cursor},
        }

    def api_views_publish(self, args: Any) -> dict[str, Any]:
        check_blocks(args["view"]["blocks"])
        self.homes[args["user_id"]] = args["view"]
        return {}

    def api_views_open(self, args: Any) -> dict[str, Any]:
        user = self._triggers.pop(args["trigger_id"], None)
        if user is None:
            raise SlackError("expired_trigger_id")
        view = args["view"]
        if len(view["title"]["text"]) > 24:
            raise SlackError("invalid_arguments")
        check_blocks(view["blocks"])
        self.views.append((user, view))
        return {"view": view}

    def api_files_getUploadURLExternal(self, args: Any) -> dict[str, Any]:
        name = f"F{next(self._counter)}"
        self.uploads[name] = {"filename": args["filename"], "content": ""}
        url = f"http://127.0.0.1:{self._server.server_port}/upload/{name}"
        return {"upload_url": url, "file_id": name}

    def api_files_completeUploadExternal(self, args: Any) -> dict[str, Any]:
        items = args["files"]
        for item in json.loads(items) if isinstance(items, str) else items:
            upload = self.uploads[item["id"]]
            self._check_channel(args["channel_id"])
            self.messages.append(
                Message(
                    args["channel_id"],
                    BOT,
                    "",
                    self._ts(),
                    args.get("thread_ts", ""),
                    files=[{"id": item["id"], "name": upload["filename"]}],
                )
            )
        return {"files": [{"id": i} for i in self.uploads]}


class _Answer(threading.Event):
    payload: dict[str, Any] | None = None


# --- Blocks --------------------------------------------------------------------

_VALUE_KEYS = {
    "radio_buttons": "selected_option",
    "plain_text_input": "value",
    "url_text_input": "value",
    "number_input": "value",
    "users_select": "selected_user",
    "multi_channels_select": "selected_channels",
    "datetimepicker": "selected_date_time",
    "checkboxes": "selected_options",
}
_INITIAL_KEYS = {
    "initial_value": "value",
    "initial_user": "selected_user",
    "initial_option": "selected_option",
    "initial_channels": "selected_channels",
    "initial_date_time": "selected_date_time",
    "initial_options": "selected_options",
}


def _initial(element: dict[str, Any]) -> dict[str, Any]:
    found = {_INITIAL_KEYS[k]: v for k, v in element.items() if k in _INITIAL_KEYS}
    return found or {_VALUE_KEYS[element["type"]]: None}


def _elements(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found = []
    for block in blocks:
        found += block.get("elements", [])
        found += [block[k] for k in ("accessory", "element") if k in block]
    return found


def check_blocks(blocks: list[dict[str, Any]]) -> None:
    """Slack's documented limits, for the kinds of block Sherpa uses."""
    problems = []
    if len(blocks) > 100:
        problems.append("more than 100 blocks")
    ids = [b["block_id"] for b in blocks if "block_id" in b]
    if len(ids) != len(set(ids)):
        problems.append("the same block_id twice")
    markdown = sum(len(b["text"]) for b in blocks if b["type"] == "markdown")
    if markdown > 12_000:
        problems.append("too much markdown")
    for block in blocks:
        Block.parse(json.loads(json.dumps(block))).validate_json()  # type: ignore[union-attr]
        match block["type"]:
            case "section":
                if not 1 <= len(block["text"]["text"]) <= 3000:
                    problems.append("section text")
            case "header":
                if not 1 <= len(block["text"]["text"]) <= 150:
                    problems.append("header text")
            case "actions":
                names = [e["action_id"] for e in block["elements"]]
                if len(names) != len(set(names)) or not 1 <= len(names) <= 25:
                    problems.append("actions")
            case "input":
                if len(block["label"]["text"]) > 2000:
                    problems.append("label")
    for element in _elements(blocks):
        if element["type"] == "button":
            if (
                len(element["text"]["text"]) > 75
                or len(element.get("value", "")) > 2000
            ):
                problems.append("button")
            confirm = element.get("confirm")
            if confirm and (
                len(confirm["title"]["text"]) > 100
                or len(confirm["text"]["text"]) > 300
                or len(confirm["confirm"]["text"]) > 30
            ):
                problems.append("confirm")
        for option in element.get("options", []):
            if len(option["text"]["text"]) > 75:
                problems.append("option text")
    if problems:
        raise SlackError(f"invalid_blocks: {', '.join(problems)}")


# --- WebSocket frames ----------------------------------------------------------


def _send_frame(sock: socket.socket, data: bytes, *, opcode: int = 1) -> None:
    size = len(data)
    if size < 126:
        head = struct.pack("!BB", 0x80 | opcode, size)
    elif size < 65536:
        head = struct.pack("!BBH", 0x80 | opcode, 126, size)
    else:
        head = struct.pack("!BBQ", 0x80 | opcode, 127, size)
    sock.sendall(head + data)


def _read_exactly(sock: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise ConnectionError
        data += part
    return data


def _read_frame(sock: socket.socket) -> tuple[int, bytes]:
    first, second = _read_exactly(sock, 2)
    size = second & 0x7F
    if size == 126:
        (size,) = struct.unpack("!H", _read_exactly(sock, 2))
    elif size == 127:
        (size,) = struct.unpack("!Q", _read_exactly(sock, 8))
    mask = _read_exactly(sock, 4) if second & 0x80 else b"\0\0\0\0"
    data = bytes(b ^ mask[i % 4] for i, b in enumerate(_read_exactly(sock, size)))
    return first & 0x0F, data
