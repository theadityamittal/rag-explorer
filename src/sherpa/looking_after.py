"""For whoever runs Sherpa: how it's doing, and going back to a backup."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from sherpa.store import Store, utc_now
from sherpa.trial import IN_USE, TRIAL

if TYPE_CHECKING:
    from pathlib import Path

    from sherpa.settings import Settings

SILENT_AFTER = timedelta(minutes=5)


def pulse(store: Store, *, is_connected: bool, now: datetime) -> None:
    """Written once a minute, for the two commands below."""
    store.set("pulse", {"at": now.isoformat(), "connected": is_connected})


def health(settings: Settings, *, now: datetime | None = None) -> tuple[bool, str]:
    """One line on whether it's running. Docker asks this every minute."""
    if not settings.database_path.exists():
        return False, "It hasn't been started yet."
    # Only a look: opening a Store could update the database under a running Sherpa
    address = f"file:{settings.database_path}?mode=ro"
    with closing(sqlite3.connect(address, uri=True, timeout=5)) as db:
        row = db.execute("SELECT value FROM settings WHERE name = 'pulse'").fetchone()
    last = json.loads(row[0]) if row else None
    if not last:
        return False, "It hasn't been started yet."
    ago = (now or utc_now()) - datetime.fromisoformat(last["at"])
    if ago > SILENT_AFTER:
        return False, f"It isn't running. It last was {_ago(ago)} ago."
    if not last["connected"]:
        return False, "It's running, but not connected to Slack."
    return True, "It's running and connected to Slack."


def status(settings: Settings, *, now: datetime | None = None) -> str:
    """How it's doing, without anything that people wrote."""
    moment = now or utc_now()
    _, words = health(settings, now=moment)
    if not settings.database_path.exists():
        return words
    store = Store(settings.database_path)
    lines = [words]

    counts = store.job_counts(moment - timedelta(days=1))
    lines.append(
        f"Last 24 hours: {counts['done']} answered or done, {counts['failed']} failed"
    )
    if counts["waiting"]:
        lines.append(f"Waiting: {counts['waiting']}")
    if counts["held"]:
        lines.append(
            f"Held: {counts['held']}, until a coordinator allows the AI in Slack"
        )
    for by, messages, tokens_in, tokens_out in store.usage_since(
        moment - timedelta(days=7)
    ):
        lines.append(
            f"Last 7 days with {by}: {messages} messages, {tokens_in:,} tokens in, "
            f"{tokens_out:,} out"
        )
    if in_use := store.get(IN_USE):
        lines.append(f"AI model in use: {in_use['name']}")
    if trial := store.get(TRIAL):
        done = f", {trial['done']} of {trial['of']} done" if "done" in trial else ""
        lines.append(f"Test of {trial['name']}: {trial['state']}{done}")
    if problem := store.get("search_problem", ""):
        lines.append(f"Search by meaning is off: {problem}")
    if backups := _backups(settings):
        lines.append(f"Latest backup: {backups[-1].name}")
    store.close()
    return "\n".join(lines)


def _backups(settings: Settings) -> list[Path]:
    """The oldest first."""
    found = settings.backup_dir.glob("*.db")
    return sorted(found, key=lambda p: p.stat().st_mtime)


def restore(settings: Settings, name: str) -> tuple[bool, str]:
    """Go back to a backup. The database of today is kept beside it.

    Whoever deleted their data since then stays deleted: see ``Store.erase_person``.
    """
    names = [p.name for p in _backups(settings)]
    if not name:
        if not names:
            return False, f"There are no backups in {settings.backup_dir} yet."
        return True, "\n".join(
            ["Backups, the newest last:", *names, "", f"sherpa restore {names[-1]}"]
        )
    if name not in names:
        return False, f"There's no {name}. There is: {', '.join(names) or 'nothing'}"

    path = settings.database_path
    kept = settings.backup_dir / f"replaced-{utc_now():%Y-%m-%d-%H%M%S-%f}.db"
    if path.exists():
        # Through the database, or what was written last could be missing
        old = Store(path)
        old.back_up(kept)
        old.close()
    for leftover in (path, *path.parent.glob(f"{path.name}-*")):
        leftover.unlink(missing_ok=True)
    shutil.copyfile(settings.backup_dir / name, path)

    store = Store(path)
    store.after_restoring()
    store.close()
    return True, (
        f"Back to {name}. Until then nothing is lost, and later changes are gone. "
        f"Messages from in between aren't answered again.\nThe database it replaced is "
        f"{kept.name}, in case you want it back. Start Sherpa again to use this one."
    )


def _ago(time: timedelta) -> str:
    minutes = int(time.total_seconds() // 60)
    if minutes < 120:
        return f"{minutes} minutes"
    return f"{minutes // 60} hours" if minutes < 2880 else f"{minutes // 1440} days"
