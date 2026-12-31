"""Turn what Slack sends into jobs."""

from __future__ import annotations

from typing import Any

_FILE_FIELDS = ("id", "name", "filetype", "url_private", "url_private_download")


def message_job(event: dict[str, Any]) -> dict[str, Any] | None:
    """A direct message to answer, or None if it isn't one.

    The key is the channel and the message's own time. Slack can deliver one message
    more than once with different event ids, and catching up finds it with none.
    """
    if event.get("bot_id") or event.get("subtype") not in (None, "file_share"):
        return None
    if not event.get("user") or not event.get("ts"):
        return None
    ts, thread_ts = event["ts"], event.get("thread_ts") or ""
    if event["channel"].startswith("D"):
        # A direct message is one conversation. Only what's written in a thread is
        # answered in it
        thread_ts = "" if thread_ts == ts else thread_ts
    else:
        thread_ts = thread_ts or ts
    files = [
        {k: f[k] for k in _FILE_FIELDS if k in f} for f in event.get("files") or []
    ]
    if not (event.get("text") or "").strip() and not files:
        return None
    return {
        "key": f"message:{event['channel']}:{ts}",
        "user_id": event["user"],
        "kind": "message",
        "payload": {
            "channel": event["channel"],
            "ts": ts,
            "thread_ts": thread_ts,
            "text": event.get("text") or "",
            "files": files,
        },
    }


def mention_job(event: dict[str, Any]) -> dict[str, Any] | None:
    """A question asked in a channel by mentioning Sherpa."""
    job = message_job(event)
    if job is None or event["channel"].startswith("D"):
        return None  # in a direct message it also arrives as a message
    return {**job, "kind": "mention"}
