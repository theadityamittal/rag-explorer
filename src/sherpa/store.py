"""Everything Sherpa remembers, in one SQLite file.

One process writes. Each thread has its own connection, and writes that belong
together share a transaction: ``with store.transaction(): ...``.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sherpa.migrate import bring_up_to_date
from sherpa.models import (
    Action,
    Approval,
    Channel,
    Introduction,
    Job,
    OrganizationSetup,
    Passage,
    Person,
    PersonProgress,
    PersonState,
    Playbook,
    PluginCall,
    Question,
    Reminder,
    Slot,
    Step,
    StepAbout,
    StepState,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from collections.abc import Set as AbstractSet
    from pathlib import Path

SYSTEM = "system"  # owner of jobs that belong to nobody in particular
SHOWN = 20  # messages of a conversation that the model is shown
RARE = 0.05  # a word is rare when it's in fewer than this part of the passages

_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "some",
        "that",
        "the",
        "their",
        "them",
        "there",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


class NotAvailableError(Exception):
    """Something a person asked for can't be done, with words that say why."""


def utc_now() -> datetime:
    return datetime.now(UTC)


class Store:
    """The database, as methods named for what the rest of the code needs."""

    def __init__(self, path: Path, *, now: Callable[[], datetime] = utc_now) -> None:
        self._path = path
        self._now = now
        self._local = threading.local()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._deleted = path.with_name("deleted.jsonl")
        bring_up_to_date(path, back_up=self._back_up_before_update)

    # --- Connections -----------------------------------------------------------

    @property
    def _db(self) -> sqlite3.Connection:
        db: sqlite3.Connection | None = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(self._path, isolation_level=None, timeout=10)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = FULL")
            db.execute("PRAGMA secure_delete = ON")
            self._local.db = db
        return db

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """All or nothing. Calls inside another transaction join it."""
        db = self._db
        if db.in_transaction:
            yield db
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")

    def close(self) -> None:
        db = getattr(self._local, "db", None)
        if db is not None:
            db.close()
            self._local.db = None

    def _all(self, sql: str, *values: Any) -> list[sqlite3.Row]:
        return self._db.execute(sql, values).fetchall()

    def _one(self, sql: str, *values: Any) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self._db.execute(sql, values).fetchone()
        return row

    def _run(self, sql: str, *values: Any) -> sqlite3.Cursor:
        with self.transaction() as db:
            return db.execute(sql, values)

    def _stamp(self) -> str:
        return _text(self._now())

    # --- Settings --------------------------------------------------------------

    def get(self, name: str, default: Any = None) -> Any:
        row = self._one("SELECT value FROM settings WHERE name = ?", name)
        return json.loads(row["value"]) if row else default

    def set(self, name: str, value: Any) -> None:
        self._run(
            "INSERT INTO settings VALUES (?, ?) "
            "ON CONFLICT (name) DO UPDATE SET value = excluded.value",
            name,
            json.dumps(value),
        )

    def setup(self) -> OrganizationSetup:
        saved = self.get("setup")
        if not saved:
            return OrganizationSetup()
        channels = tuple(Channel(**c) for c in saved.pop("channels", []))
        return OrganizationSetup(**saved, channels=channels)

    def save_setup(self, setup: OrganizationSetup) -> None:
        self.set("setup", asdict(setup))

    # --- Inbox -----------------------------------------------------------------

    def add_job(
        self,
        *,
        key: str,
        user_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
    ) -> bool:
        """Save something to do. False means it was already there."""
        added = self._run(
            "INSERT OR IGNORE INTO inbox "
            "(key, user_id, kind, payload, not_before, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            key,
            user_id,
            kind,
            json.dumps(payload or {}),
            self._stamp(),
            self._stamp(),
        )
        return added.rowcount == 1

    def claim_job(self) -> Job | None:
        """Take the oldest waiting job whose person has nothing running or earlier."""
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM inbox j WHERE status = 'waiting' AND not_before <= ? "
                "AND NOT EXISTS (SELECT 1 FROM inbox k WHERE k.user_id = j.user_id "
                "  AND (k.status = 'running' OR (k.status = 'waiting' AND k.id < j.id))) "
                "ORDER BY id LIMIT 1",
                (self._stamp(),),
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE inbox SET status = 'running', tries = tries + 1, started_at = ? "
                "WHERE id = ?",
                (self._stamp(), row["id"]),
            )
        job = self.job(row["id"])
        assert job is not None
        return job

    def job(self, job_id: int) -> Job | None:
        row = self._one("SELECT * FROM inbox WHERE id = ?", job_id)
        return _job(row) if row else None

    def save_reply(self, job_id: int, reply: str) -> None:
        self._run("UPDATE inbox SET reply = ? WHERE id = ?", reply, job_id)

    def finish_job(self, job_id: int, status: str = "done", error: str = "") -> None:
        """It's dealt with, so what was said goes. The key stays, to know it again."""
        self._run(
            "UPDATE inbox SET status = ?, error = ?, finished_at = ?, payload = '{}', "
            "reply = NULL WHERE id = ?",
            status,
            error or None,
            self._stamp(),
            job_id,
        )

    def retry_job(self, job_id: int, *, after: timedelta, error: str) -> None:
        self._run(
            "UPDATE inbox SET status = 'waiting', not_before = ?, error = ? WHERE id = ?",
            _text(self._now() + after),
            error,
            job_id,
        )

    def hold_job(self, job_id: int) -> None:
        """Keep it for when a coordinator has allowed the AI."""
        self._run("UPDATE inbox SET status = 'held', tries = 0 WHERE id = ?", job_id)

    def release_jobs(self) -> None:
        self._run("UPDATE inbox SET status = 'waiting' WHERE status = 'held'")

    def recover_jobs(self) -> int:
        """After a crash: whatever was running goes back in the queue."""
        return self._run(
            "UPDATE inbox SET status = 'waiting' WHERE status = 'running'"
        ).rowcount

    def request_stop(self, *, channel_id: str, thread_ts: str) -> None:
        self._run(
            "UPDATE inbox SET stop_requested = 1 WHERE status IN ('running', 'waiting') "
            "AND json_extract(payload, '$.channel') = ? "
            "AND json_extract(payload, '$.thread_ts') = ?",
            channel_id,
            thread_ts,
        )

    def request_stop_of(self, key: str, *, user_id: str) -> bool:
        """Stop one message, if it's theirs. False if it's already dealt with."""
        cursor = self._run(
            "UPDATE inbox SET stop_requested = 1 WHERE status IN ('running', 'waiting') "
            "AND key = ? AND user_id = ? AND reply IS NULL",
            key,
            user_id,
        )
        return cursor.rowcount > 0

    def stop_requested(self, job_id: int) -> bool:
        row = self._one("SELECT stop_requested FROM inbox WHERE id = ?", job_id)
        return bool(row and row["stop_requested"])

    def add_usage(
        self, job_id: int, *, tokens_in: int, tokens_out: int, by: str = ""
    ) -> None:
        """Count a model call, and note which model answered last."""
        self._run(
            "UPDATE inbox SET model_calls = model_calls + 1, answered_by = ?, "
            "tokens_in = tokens_in + ?, tokens_out = tokens_out + ? WHERE id = ?",
            by,
            tokens_in,
            tokens_out,
            job_id,
        )

    def answered_by_since(self, by: str, since: datetime) -> int:
        """Messages one model answered."""
        row = self._one(
            "SELECT count(*) AS n FROM inbox WHERE answered_by = ? AND created_at > ?",
            by,
            _text(since),
        )
        return int(row["n"]) if row else 0

    def answered_today(self, user_id: str | None = None) -> int:
        """Messages that used the model in the last 24 hours."""
        row = self._one(
            "SELECT count(*) AS n FROM inbox WHERE model_calls > 0 AND created_at > ? "
            "AND (? IS NULL OR user_id = ?)",
            _text(self._now() - timedelta(days=1)),
            user_id,
            user_id,
        )
        return int(row["n"]) if row else 0

    def failed_since(self, since: datetime) -> int:
        row = self._one(
            "SELECT count(*) AS n FROM inbox WHERE status = 'failed' AND finished_at > ?",
            _text(since),
        )
        return int(row["n"]) if row else 0

    def job_counts(self, since: datetime) -> dict[str, int]:
        """How many are in each state: finished ones since then, others at all."""
        rows = self._all(
            "SELECT status, count(*) AS n FROM inbox "
            "WHERE status IN ('waiting', 'held') OR finished_at > ? GROUP BY status",
            _text(since),
        )
        found = dict.fromkeys(("done", "failed", "waiting", "held"), 0)
        return found | {r["status"]: r["n"] for r in rows}

    def usage_since(self, since: datetime) -> list[tuple[str, int, int, int]]:
        """(model, messages, tokens in, tokens out) for each model that answered."""
        rows = self._all(
            "SELECT answered_by, count(*) AS n, sum(tokens_in) AS i, "
            "sum(tokens_out) AS o FROM inbox "
            "WHERE answered_by != '' AND created_at > ? GROUP BY answered_by",
            _text(since),
        )
        return [(r["answered_by"], r["n"], r["i"], r["o"]) for r in rows]

    def recent_jobs(self, limit: int) -> list[sqlite3.Row]:
        return self._all("SELECT * FROM inbox ORDER BY id DESC LIMIT ?", limit)

    # --- Actions and posts -----------------------------------------------------

    def start_action(
        self, job_id: int, *, tool: str, arguments: dict[str, Any], changes: bool
    ) -> int:
        cursor = self._run(
            "INSERT INTO actions (job_id, tool, arguments, changes, state, created_at) "
            "VALUES (?, ?, ?, ?, 'started', ?)",
            job_id,
            tool,
            json.dumps(arguments),
            changes,
            self._stamp(),
        )
        return int(cursor.lastrowid or 0)

    def finish_action(self, action_id: int, result: dict[str, Any]) -> None:
        self._run(
            "UPDATE actions SET state = 'done', result = ? WHERE id = ?",
            json.dumps(result),
            action_id,
        )

    def actions(self, job_id: int) -> list[Action]:
        rows = self._all("SELECT * FROM actions WHERE job_id = ? ORDER BY id", job_id)
        return [
            Action(
                id=r["id"],
                tool=r["tool"],
                arguments=json.loads(r["arguments"]),
                changes=bool(r["changes"]),
                state=r["state"],
                result=json.loads(r["result"]) if r["result"] else None,
            )
            for r in rows
        ]

    def begin_post(self, *, key: str, channel_id: str) -> str:
        """Note that a message is about to go out. Returns what was known before:
        "new", "sending" (a try that never finished) or "sent"."""
        with self.transaction() as db:
            row = db.execute("SELECT state FROM posts WHERE key = ?", (key,)).fetchone()
            if row:
                return str(row["state"])
            db.execute(
                "INSERT INTO posts VALUES (?, 'sending', ?, ?)",
                (key, channel_id, self._stamp()),
            )
        return "new"

    def finish_post(self, key: str) -> None:
        self._run("UPDATE posts SET state = 'sent' WHERE key = ?", key)

    def forget_post(self, key: str) -> None:
        """Slack refused it, so it certainly didn't go out."""
        self._run("DELETE FROM posts WHERE key = ? AND state = 'sending'", key)

    def is_posting(self, key: str) -> bool:
        row = self._one("SELECT 1 FROM posts WHERE key = ? AND state = 'sending'", key)
        return row is not None

    def notes_left_behind(self, start: str) -> list[tuple[str, str]]:
        """(key, channel) of notes about jobs that nobody is working on any more."""
        rows = self._all(
            "SELECT key, channel_id FROM posts WHERE state = 'sending' "
            "AND substr(key, 1, length(?)) = ? AND NOT EXISTS (SELECT 1 FROM inbox "
            "WHERE inbox.key = substr(posts.key, length(?) + 1) "
            "AND inbox.status IN ('waiting', 'running', 'held'))",
            start,
            start,
            start,
        )
        return [(r["key"], r["channel_id"]) for r in rows]

    # --- People ----------------------------------------------------------------

    def person(self, user_id: str) -> Person | None:
        row = self._one("SELECT * FROM people WHERE user_id = ?", user_id)
        return _person(row) if row else None

    def people(self, *states: PersonState) -> list[Person]:
        marks = ", ".join("?" for _ in states) or "state"
        rows = self._all(
            f"SELECT * FROM people WHERE state IN ({marks}) ORDER BY joined_at, user_id",
            *states,
        )
        return [_person(r) for r in rows]

    def add_person(self, user_id: str, **fields: Any) -> bool:
        """Record someone. False means they were already known."""
        added = self._run("INSERT OR IGNORE INTO people (user_id) VALUES (?)", user_id)
        if added.rowcount and fields:
            self.update_person(user_id, **fields)
        return added.rowcount == 1

    def update_person(self, user_id: str, **fields: Any) -> None:
        names = [f for f in fields if f in _PERSON_COLUMNS]
        if len(names) != len(fields):
            raise ValueError(f"unknown fields: {set(fields) - set(names)}")
        self._run(
            f"UPDATE people SET {', '.join(f'{n} = ?' for n in names)} WHERE user_id = ?",
            *(_column(fields[n]) for n in names),
            user_id,
        )

    def restart_person(self, user_id: str) -> None:
        """Begin again: the plan, the conversation and everything pending goes."""
        self._note_deletion(user_id, "restart")
        with self.transaction() as db:
            self._drop_pending(db, user_id)
            db.execute("DELETE FROM steps WHERE user_id = ?", (user_id,))
            db.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
            db.execute(
                "UPDATE people SET state = 'intake', role = '', facts = '[]', "
                "check_ins = 0, checked_in_at = NULL, check_ins_off = 0, "
                "finished_at = NULL, forget_before = ? WHERE user_id = ?",
                (self._stamp(), user_id),
            )

    def erase_person(self, user_id: str, *, except_job: int = 0) -> None:
        """Delete what Sherpa holds about someone.

        The Slack id stays, marked as existing, so they aren't greeted as new. An
        answer a coordinator saved for everyone stays too: it doesn't name them.

        It's also noted in a file of its own, so that going back to a backup doesn't
        bring them back.
        """
        self._note_deletion(user_id, "all")
        with self.transaction() as db:
            self._drop_pending(db, user_id)
            for table in (
                "steps",
                "messages",
                "thread_messages",
                "feedback",
                "introductions",
                "plugin_calls",
            ):
                db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
            db.execute("DELETE FROM reminders WHERE user_id = ?", (user_id,))
            db.execute("DELETE FROM questions WHERE user_id = ?", (user_id,))
            db.execute(
                "DELETE FROM actions WHERE job_id IN "
                "(SELECT id FROM inbox WHERE user_id = ?)",
                (user_id,),
            )
            # The keys stay, so a message from before isn't found again and answered
            db.execute(
                "UPDATE inbox SET payload = '{}', reply = NULL, error = NULL, "
                "status = CASE WHEN status IN ('waiting', 'held') THEN 'stopped' ELSE status END "
                "WHERE user_id = ? AND id != ?",
                (user_id, except_job),
            )
            db.execute(
                "UPDATE people SET name = '', role = '', language = '', facts = '[]', state = 'existing', "
                "last_heard_at = NULL, check_ins = 0, checked_in_at = NULL, check_ins_off = 0, "
                "joined_at = NULL, finished_at = NULL, forget_before = ? WHERE user_id = ?",
                (self._stamp(), user_id),
            )

    def _note_deletion(self, user_id: str, what: str, which: str = "") -> None:
        """Kept outside the database, without what was deleted, for a restore."""
        note = {"user": user_id, "what": what, "which": which, "at": self._stamp()}
        with self._deleted.open("a") as file:
            file.write(json.dumps(note) + "\n")

    def after_restoring(self) -> None:
        """What an old database gets wrong about the time since."""
        made_at = self.get("backed_up_at", "")
        notes = self._deleted.read_text() if self._deleted.exists() else ""
        for note in map(json.loads, notes.splitlines()):
            person = self.person(note["user"])
            if person is None or note["at"] <= made_at:
                continue  # that backup knows already
            if note["what"] == "all":
                self.erase_person(person.user_id)
            elif note["what"] == "restart":
                self.restart_person(person.user_id)
            elif note["what"] == "conversation":
                self.forget_conversation(person.user_id)
            for fact in person.facts:
                if note["what"] == "fact" and note["which"] == _digest(fact):
                    self.forget_fact(person.user_id, fact)
        with self.transaction():
            # Or catching up would answer again what was answered in between
            if self.get("caught_up_at"):
                self.set("caught_up_at", self._now().timestamp())
            self._run(
                "UPDATE reminders SET state = 'sent' WHERE due_at < ?", self._stamp()
            )
            self._run(
                "UPDATE inbox SET status = 'stopped' "
                "WHERE status IN ('waiting', 'running', 'held')"
            )

    def _drop_pending(self, db: sqlite3.Connection, user_id: str) -> None:
        self.drop_waiting_calls(user_id)
        self.update_person(user_id, playbook="", playbook_left=0)
        db.execute("DELETE FROM bookings WHERE user_id = ?", (user_id,))
        db.execute(
            "DELETE FROM reminders WHERE user_id = ? AND state = 'set'", (user_id,)
        )
        db.execute(
            "UPDATE questions SET closed = 1 WHERE user_id = ? AND answer IS NULL",
            (user_id,),
        )
        db.execute(
            "UPDATE introductions SET state = 'discarded' "
            "WHERE user_id = ? AND state = 'draft'",
            (user_id,),
        )

    # --- Plans and conversation ------------------------------------------------

    def steps(self, user_id: str) -> list[Step]:
        rows = self._all("SELECT * FROM steps WHERE user_id = ? ORDER BY id", user_id)
        return [
            Step(
                r["id"],
                r["title"],
                StepState(r["state"]),
                r["note"],
                StepAbout(r["about"]),
            )
            for r in rows
        ]

    def save_steps(self, user_id: str, steps: list[Step]) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM steps WHERE user_id = ?", (user_id,))
            db.executemany(
                "INSERT INTO steps VALUES (?, ?, ?, ?, ?, ?)",
                [(user_id, s.id, s.title, s.state, s.note, s.about) for s in steps],
            )

    def add_message(self, user_id: str, role: str, text: str) -> None:
        self._run(
            "INSERT INTO messages (user_id, role, text, created_at) VALUES (?, ?, ?, ?)",
            user_id,
            role,
            text,
            self._stamp(),
        )
        # Slack keeps the rest. One more than is shown, to know that there's more
        self._run(
            "DELETE FROM messages WHERE user_id = ? AND id NOT IN (SELECT id FROM "
            "messages WHERE user_id = ? ORDER BY id DESC LIMIT ?)",
            user_id,
            user_id,
            SHOWN + 1,
        )

    def recent_messages(
        self, user_id: str, limit: int = SHOWN, max_chars: int = 12_000
    ) -> list[dict[str, str]]:
        """The end of the conversation, as much as leaves a small model some room."""
        rows = self._all(
            "SELECT role, text FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            user_id,
            limit,
        )
        return _newest(rows, max_chars)

    def has_older_messages(self, user_id: str) -> bool:
        """Whether there's more than ``recent_messages`` gives."""
        row = self._one("SELECT count(*) AS n FROM messages WHERE user_id = ?", user_id)
        return bool(row and row["n"] > len(self.recent_messages(user_id)))

    def shown_from(self, user_id: str) -> datetime | None:
        """When the part of the conversation starts that ``recent_messages`` gives."""
        rows = self._all(
            "SELECT created_at FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            user_id,
            len(self.recent_messages(user_id)),
        )
        return _moment(rows[-1]["created_at"]) if rows else None

    def forget_fact(self, user_id: str, fact: str) -> None:
        with self.transaction():
            person = self.person(user_id)
            if person:
                self._note_deletion(user_id, "fact", _digest(fact))
                facts = [f for f in person.facts if f != fact]
                self.update_person(user_id, facts=facts)

    def forget_conversation(self, user_id: str, *, except_job: int = 0) -> None:
        """What was said goes, and stays unread in Slack. The plan stays."""
        self._note_deletion(user_id, "conversation")
        with self.transaction() as db:
            db.execute(
                "UPDATE actions SET arguments = '{}', result = '{}' WHERE job_id IN "
                "(SELECT id FROM inbox WHERE user_id = ? AND id != ? "
                "AND status NOT IN ('waiting', 'running', 'held'))",
                (user_id, except_job),
            )
            for table in ("messages", "thread_messages"):
                db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
            db.execute(
                "UPDATE plugin_calls SET arguments = '{}' "
                "WHERE user_id = ? AND state NOT IN ('waiting', 'started')",
                (user_id,),
            )
            db.execute(
                "UPDATE inbox SET payload = '{}', reply = NULL, error = NULL "
                "WHERE user_id = ? AND id != ? "
                "AND status NOT IN ('waiting', 'running', 'held')",
                (user_id, except_job),
            )
            self.update_person(user_id, forget_before=self._now())

    def add_thread_message(
        self, *, channel_id: str, thread_ts: str, user_id: str, role: str, text: str
    ) -> None:
        self._run(
            "INSERT INTO thread_messages "
            "(channel_id, thread_ts, user_id, role, text, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            channel_id,
            thread_ts,
            user_id,
            role,
            text,
            self._stamp(),
        )

    def thread_messages(
        self, channel_id: str, thread_ts: str, limit: int = 12, max_chars: int = 6_000
    ) -> list[dict[str, str]]:
        """What was asked and answered in one thread of a channel so far."""
        rows = self._all(
            "SELECT role, text FROM thread_messages WHERE channel_id = ? "
            "AND thread_ts = ? ORDER BY id DESC LIMIT ?",
            channel_id,
            thread_ts,
            limit,
        )
        return _newest(rows, max_chars)

    def last_message_at(self, user_id: str) -> datetime | None:
        row = self._one(
            "SELECT max(created_at) AS at FROM messages WHERE user_id = ?", user_id
        )
        return _time(row["at"]) if row else None

    def progress(self) -> list[PersonProgress]:
        """Everyone being onboarded or finished, for coordinators."""
        found = self.people(
            PersonState.WAITING,
            PersonState.INTAKE,
            PersonState.ONBOARDING,
            PersonState.FINISHED,
        )
        return [
            PersonProgress(
                person=p,
                steps=tuple(self.steps(p.user_id)),
                booked_at=slot.starts_at if (slot := self.booking(p.user_id)) else None,
            )
            for p in found
        ]

    # --- What Sherpa has read --------------------------------------------------

    def replace_sources(self, kind: str, documents: Iterable[dict[str, Any]]) -> int:
        """Swap everything of one kind for these documents, in one go."""
        with self.transaction() as db:
            for row in db.execute(
                "SELECT id FROM sources WHERE kind = ?", (kind,)
            ).fetchall():
                self._delete_source(db, row["id"])
            count = 0
            for document in documents:
                self.save_source(kind=kind, **document)
                count += 1
        return count

    def save_source(
        self,
        *,
        kind: str,
        name: str,
        title: str,
        passages: list[tuple[str, int | None]],
        url: str = "",
    ) -> None:
        """Save one document as passages of (text, page). An older copy goes."""
        with self.transaction() as db:
            old = db.execute(
                "SELECT id FROM sources WHERE kind = ? AND name = ?", (kind, name)
            ).fetchone()
            if old:
                self._delete_source(db, old["id"])
            source_id = db.execute(
                "INSERT INTO sources (kind, name, title, url, read_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (kind, name, title, url, self._stamp()),
            ).lastrowid
            for text, page in passages:
                passage_id = db.execute(
                    "INSERT INTO passages (source_id, page, text, vector_id) "
                    "VALUES (?, ?, ?, ?)",
                    (source_id, page, text, _vector_id(title, text)),
                ).lastrowid
                db.execute(
                    "INSERT INTO passages_index (rowid, title, text) VALUES (?, ?, ?)",
                    (passage_id, title, text),
                )

    def _delete_source(self, db: sqlite3.Connection, source_id: int) -> None:
        db.execute(
            "DELETE FROM passages_index WHERE rowid IN "
            "(SELECT id FROM passages WHERE source_id = ?)",
            (source_id,),
        )
        db.execute("DELETE FROM sources WHERE id = ?", (source_id,))

    def sources(self) -> list[sqlite3.Row]:
        return self._all(
            "SELECT s.id, s.kind, s.name, s.title, s.url, s.read_at, count(p.id) AS passages "
            "FROM sources s LEFT JOIN passages p ON p.source_id = s.id "
            "GROUP BY s.id ORDER BY s.kind, s.title"
        )

    def remove_source(self, source_id: int) -> None:
        with self.transaction() as db:
            self._delete_source(db, source_id)

    def search(self, query: str, limit: int = 6) -> list[Passage]:
        """Passages that share words with the query, the closest first."""
        return [passage for passage, _ in self.search_scored(query, limit)]

    def search_scored(self, query: str, limit: int) -> list[tuple[Passage, float]]:
        """The same, each with how well its words fit. Higher is better."""
        words = search_words(query)
        if not words:
            return []
        rows = self._all(
            "SELECT p.id, p.text, p.page, s.title, s.url, s.kind, "
            "-bm25(passages_index, 4.0, 1.0) AS score "
            "FROM passages_index i JOIN passages p ON p.id = i.rowid "
            "JOIN sources s ON s.id = p.source_id "
            "WHERE passages_index MATCH ? "
            "ORDER BY score DESC LIMIT ?",
            any_of(words),
            limit,
        )
        return [(_passage(r), r["score"]) for r in rows]

    def with_rare_words(self, query: str) -> AbstractSet[int]:
        """Passages that share a word with the query that few others have."""
        total = self._one("SELECT count(*) AS n FROM passages")
        few = max(1, int((total["n"] if total else 0) * RARE))
        found = set[int]()
        for word in search_words(query):
            rows = self._all(
                "SELECT rowid FROM passages_index WHERE passages_index MATCH ? LIMIT ?",
                any_of([word]),
                few + 1,
            )
            if len(rows) <= few:
                found.update(r["rowid"] for r in rows)
        return found

    # --- Playbooks and plugins -------------------------------------------------

    def playbooks(self) -> list[Playbook]:
        return [
            Playbook(**r) for r in self._all("SELECT * FROM playbooks ORDER BY name")
        ]

    def save_playbook(
        self, *, name: str, use_when: str, text: str, origin: str
    ) -> None:
        """Add one, or replace the one with that name."""
        self._run(
            "INSERT INTO playbooks (name, use_when, text, origin) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (name) DO UPDATE SET use_when = excluded.use_when, "
            "text = excluded.text, origin = excluded.origin",
            name,
            use_when,
            text,
            origin,
        )

    def remove_playbook(self, playbook_id: int) -> None:
        self._run("DELETE FROM playbooks WHERE id = ?", playbook_id)

    def plugin_approvals(self) -> list[Approval]:
        rows = self._all(
            "SELECT server, tool, pin, for_everyone, only_looks, is_on "
            "FROM plugin_tools ORDER BY set_at, server, tool"
        )
        return [
            Approval(
                r["server"],
                r["tool"],
                r["pin"],
                for_everyone=bool(r["for_everyone"]),
                only_looks=bool(r["only_looks"]),
                is_on=bool(r["is_on"]),
            )
            for r in rows
        ]

    def save_approval(self, approval: Approval, *, by: str) -> None:
        self._run(
            "INSERT OR REPLACE INTO plugin_tools VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            approval.server,
            approval.tool,
            approval.pin,
            approval.for_everyone,
            approval.only_looks,
            approval.is_on,
            by,
            self._stamp(),
        )

    def switch_off(self, server: str, tool: str) -> None:
        self._run(
            "UPDATE plugin_tools SET is_on = 0 WHERE server = ? AND tool = ?",
            server,
            tool,
        )

    def add_plugin_call(
        self,
        *,
        user_id: str,
        server: str,
        tool: str,
        pin: str,
        arguments: dict[str, Any],
        state: str,
    ) -> int:
        """Note a call before it's made, or before its card is shown."""
        with self.transaction() as db:
            cursor = db.execute(
                "INSERT INTO plugin_calls "
                "(user_id, server, tool, pin, arguments, state, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    user_id,
                    server,
                    tool,
                    pin,
                    json.dumps(arguments, ensure_ascii=False),
                    state,
                    self._stamp(),
                ),
            )
        return int(cursor.lastrowid or 0)

    def show_call(self, call_id: int, *, asked_in: str) -> None:
        """Its card is about to be sent, so from now on a Yes counts. One waits."""
        with self.transaction() as db:
            call = self.plugin_call(call_id)
            assert call
            self.drop_waiting_calls(call.user_id)
            db.execute(
                "UPDATE plugin_calls SET state = 'waiting', asked_in = ? WHERE id = ?",
                (asked_in, call_id),
            )

    def has_used_plugins(self, user_id: str) -> bool:
        row = self._one(
            "SELECT 1 FROM plugin_calls WHERE user_id = ? "
            "AND state IN ('started', 'done', 'failed', 'unknown')",
            user_id,
        )
        return row is not None

    def plugin_call(self, call_id: int) -> PluginCall | None:
        row = self._one("SELECT * FROM plugin_calls WHERE id = ?", call_id)
        return _plugin_call(row) if row else None

    def waiting_call(self, user_id: str) -> PluginCall | None:
        row = self._one(
            "SELECT * FROM plugin_calls WHERE user_id = ? AND state = 'waiting'",
            user_id,
        )
        return _plugin_call(row) if row else None

    def unfinished_call(self, user_id: str) -> PluginCall | None:
        """One that was cut short. Each person's messages are dealt with one by one, so
        nothing else can be in the middle of it."""
        row = self._one(
            "SELECT * FROM plugin_calls WHERE user_id = ? AND state = 'started' "
            "AND asked_in != '' ORDER BY id DESC LIMIT 1",
            user_id,
        )
        return _plugin_call(row) if row else None

    def start_plugin_call(self, call_id: int) -> bool:
        """From waiting to started. Only one can ever do that."""
        return (
            self._run(
                "UPDATE plugin_calls SET state = 'started' "
                "WHERE id = ? AND state = 'waiting'",
                call_id,
            ).rowcount
            == 1
        )

    def finish_plugin_call(self, call_id: int, state: str) -> None:
        self._run("UPDATE plugin_calls SET state = ? WHERE id = ?", state, call_id)

    def drop_waiting_calls(self, user_id: str) -> bool:
        dropped = self._run(
            "UPDATE plugin_calls SET state = 'dropped' "
            "WHERE user_id = ? AND state = 'waiting'",
            user_id,
        )
        return dropped.rowcount > 0

    def plugin_calls_today(self, user_id: str) -> int:
        row = self._one(
            "SELECT count(*) AS n FROM plugin_calls WHERE user_id = ? "
            "AND state NOT IN ('drafted', 'waiting', 'dropped') AND created_at > ?",
            user_id,
            _text(self._now() - timedelta(days=1)),
        )
        return int(row["n"]) if row else 0

    def unknown_calls_since(self, since: datetime) -> list[PluginCall]:
        """Those that may or may not have happened."""
        rows = self._all(
            "SELECT * FROM plugin_calls WHERE state = 'unknown' AND created_at > ?",
            _text(since),
        )
        return [_plugin_call(r) for r in rows]

    # --- Vectors, for search by meaning ----------------------------------------

    def own_name(self) -> str:
        """Tells this Sherpa's vectors from another's in the same database."""
        with self.transaction():
            if not self.get("own_name"):
                self.set("own_name", secrets.token_hex(4))
        return str(self.get("own_name"))

    def passages_state(self) -> str:
        """Changes whenever a passage comes or goes."""
        row = self._one("SELECT max(id) AS last, count(*) AS n FROM passages")
        assert row
        return f"{row['last'] or 0} {row['n']}"

    def last_passage(self) -> int:
        row = self._one("SELECT max(id) AS last FROM passages")
        return int(row["last"] or 0) if row else 0

    def texts(self) -> dict[str, tuple[str, str]]:
        """Every passage as (title, text), under the id of its vector."""
        rows = self._all(
            "SELECT p.id, p.vector_id, p.text, s.title "
            "FROM passages p JOIN sources s ON s.id = p.source_id ORDER BY p.id"
        )
        found = {}
        for row in rows:
            name = row["vector_id"]
            if not name:  # read before there were vectors
                name = _vector_id(row["title"], row["text"])
                self._run(
                    "UPDATE passages SET vector_id = ? WHERE id = ?", name, row["id"]
                )
            found[name] = (row["title"], row["text"])
        return found

    def passages_of(self, vector_ids: list[str]) -> dict[str, Passage]:
        """The passage each vector stands for. Those that are gone are left out."""
        rows = self._all(
            "SELECT p.id, p.vector_id, p.text, p.page, s.title, s.url, s.kind "
            "FROM passages p JOIN sources s ON s.id = p.source_id "
            f"WHERE p.vector_id IN ({_marks(vector_ids)}) ORDER BY p.id DESC",
            *vector_ids,
        )
        return {r["vector_id"]: _passage(r) for r in rows}

    def mark_vectors(self, name: str, up_to: int) -> None:
        self._run("UPDATE passages SET vector_in = ? WHERE id <= ?", name, up_to)

    def without_vector(self, name: str, passage_ids: list[int]) -> list[int]:
        rows = self._all(
            f"SELECT id FROM passages WHERE vector_in != ? AND id IN ({_marks(passage_ids)})",
            name,
            *passage_ids,
        )
        return [r["id"] for r in rows]

    def vector_ids(self, space: str) -> AbstractSet[str]:
        return {
            r["id"] for r in self._all("SELECT id FROM vectors WHERE space = ?", space)
        }

    def vectors(self, space: str) -> Iterator[tuple[str, bytes]]:
        for row in self._db.execute(
            "SELECT id, vector FROM vectors WHERE space = ?", (space,)
        ):
            yield row["id"], row["vector"]

    def add_vectors(self, space: str, vectors: dict[str, bytes]) -> None:
        with self.transaction() as db:
            db.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                [(space, i, v) for i, v in vectors.items()],
            )

    def delete_vectors(self, space: str, ids: Iterable[str]) -> None:
        with self.transaction() as db:
            db.executemany(
                "DELETE FROM vectors WHERE space = ? AND id = ?",
                [(space, i) for i in ids],
            )

    def drop_other_vectors(self, space: str) -> None:
        self._run("DELETE FROM vectors WHERE space != ?", space)

    # --- Questions for a coordinator -------------------------------------------

    def add_question(self, *, job_id: int, user_id: str, text: str) -> Question:
        """Save a question. Asking the same thing in the same turn returns the first."""
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO questions (job_id, user_id, text, created_at) "
                "VALUES (?, ?, ?, ?)",
                (job_id, user_id, text, self._stamp()),
            )
            row = db.execute(
                "SELECT * FROM questions WHERE job_id = ? AND text = ?", (job_id, text)
            ).fetchone()
        return _question(row)

    def question(self, question_id: int) -> Question | None:
        row = self._one(
            "SELECT * FROM questions WHERE id = ? AND closed = 0", question_id
        )
        return _question(row) if row else None

    def has_used(self, user_id: str, tool: str) -> bool:
        """Whether a tool ever worked for someone."""
        row = self._one(
            "SELECT 1 FROM actions JOIN inbox ON inbox.id = actions.job_id "
            "WHERE inbox.user_id = ? AND actions.tool = ? "
            "AND actions.result IS NOT NULL AND actions.result NOT LIKE '{\"error\"%'",
            user_id,
            tool,
        )
        return row is not None

    def open_questions(self, user_id: str | None = None) -> list[Question]:
        rows = self._all(
            "SELECT * FROM questions WHERE answer IS NULL AND closed = 0 "
            "AND (? IS NULL OR user_id = ?) ORDER BY id",
            user_id,
            user_id,
        )
        return [_question(r) for r in rows]

    def answer_question(self, question_id: int, *, answer: str, by: str) -> bool:
        """Save the answer. False means someone else got there first."""
        done = self._run(
            "UPDATE questions SET answer = ?, answered_by = ? "
            "WHERE id = ? AND answer IS NULL AND closed = 0",
            answer,
            by,
            question_id,
        )
        return done.rowcount == 1

    # --- Orientation -----------------------------------------------------------

    def slots(self) -> list[Slot]:
        """Orientation times still ahead, the soonest first."""
        rows = self._all(
            f"{_SLOTS} WHERE s.cancelled = 0 AND s.starts_at > ? "
            "GROUP BY s.id ORDER BY s.starts_at",
            self._stamp(),
        )
        return [_slot(r) for r in rows]

    def slot(self, slot_id: int) -> Slot | None:
        row = self._one(f"{_SLOTS} WHERE s.id = ? GROUP BY s.id", slot_id)
        return _slot(row) if row else None

    def add_slot(
        self, *, starts_at: datetime, minutes: int, place: str, capacity: int
    ) -> int:
        cursor = self._run(
            "INSERT INTO slots (starts_at, minutes, place, capacity) VALUES (?, ?, ?, ?)",
            _text(starts_at),
            minutes,
            place,
            capacity,
        )
        return int(cursor.lastrowid or 0)

    def change_slot(
        self,
        slot_id: int,
        *,
        starts_at: datetime,
        minutes: int,
        place: str,
        capacity: int,
    ) -> bool:
        """Update a slot. True means the people booked on it need to hear."""
        with self.transaction() as db:
            old = self.slot(slot_id)
            if old is None:
                return False
            moved = (old.starts_at, old.minutes, old.place) != (
                starts_at,
                minutes,
                place,
            )
            db.execute(
                "UPDATE slots SET starts_at = ?, minutes = ?, place = ?, capacity = ? "
                "WHERE id = ?",
                (_text(starts_at), minutes, place, capacity, slot_id),
            )
        return moved

    def cancel_slot(self, slot_id: int) -> list[str]:
        """Withdraw a slot and free everyone on it. Returns who was booked."""
        with self.transaction() as db:
            booked = self.booked_on(slot_id)
            db.execute("UPDATE slots SET cancelled = 1 WHERE id = ?", (slot_id,))
            db.execute("DELETE FROM bookings WHERE slot_id = ?", (slot_id,))
        return booked

    def booked_on(self, slot_id: int) -> list[str]:
        rows = self._all("SELECT user_id FROM bookings WHERE slot_id = ?", slot_id)
        return [r["user_id"] for r in rows]

    def book(self, *, user_id: str, slot_id: int) -> Slot:
        """Give someone a place, moving them if they had another.

        Raises:
            NotAvailableError: If the time has gone or is full.
        """
        with self.transaction() as db:
            slot = next((s for s in self.slots() if s.id == slot_id), None)
            if slot is None:
                raise NotAvailableError("That orientation time isn't offered any more")
            if user_id not in self.booked_on(slot_id):
                if slot.is_full:
                    raise NotAvailableError("That orientation time is full")
                db.execute(
                    "INSERT INTO bookings VALUES (?, ?, ?) ON CONFLICT (user_id) "
                    "DO UPDATE SET slot_id = excluded.slot_id, created_at = excluded.created_at",
                    (user_id, slot_id, self._stamp()),
                )
        return slot

    def booking(self, user_id: str) -> Slot | None:
        row = self._one("SELECT slot_id FROM bookings WHERE user_id = ?", user_id)
        return self.slot(row["slot_id"]) if row else None

    def bookings_ahead(self) -> list[tuple[str, Slot, datetime]]:
        """Who is booked on what, and since when, for times still to come."""
        ahead = {s.id: s for s in self.slots()}
        return [
            (r["user_id"], ahead[r["slot_id"]], datetime.fromisoformat(r["created_at"]))
            for r in self._all("SELECT * FROM bookings")
            if r["slot_id"] in ahead
        ]

    def cancel_booking(self, user_id: str) -> bool:
        return (
            self._run("DELETE FROM bookings WHERE user_id = ?", user_id).rowcount == 1
        )

    # --- Reminders, introductions, feedback ------------------------------------

    def add_reminder(self, *, user_id: str, text: str, due_at: datetime) -> None:
        self._run(
            "INSERT OR IGNORE INTO reminders (user_id, text, due_at) VALUES (?, ?, ?)",
            user_id,
            text,
            _text(due_at),
        )

    def reminders(self, user_id: str) -> list[Reminder]:
        rows = self._all(
            "SELECT * FROM reminders WHERE user_id = ? AND state = 'set' ORDER BY due_at",
            user_id,
        )
        return [_reminder(r) for r in rows]

    def due_reminders(self) -> list[Reminder]:
        rows = self._all(
            "SELECT * FROM reminders WHERE state = 'set' AND due_at <= ? ORDER BY due_at",
            self._stamp(),
        )
        return [_reminder(r) for r in rows]

    def close_reminder(self, reminder_id: int) -> None:
        self._run("UPDATE reminders SET state = 'sent' WHERE id = ?", reminder_id)

    def cancel_reminder(self, reminder_id: int, *, user_id: str) -> bool:
        gone = self._run(
            "DELETE FROM reminders WHERE id = ? AND user_id = ? AND state = 'set'",
            reminder_id,
            user_id,
        )
        return gone.rowcount == 1

    def add_introduction(self, *, user_id: str, channel_id: str, text: str) -> int:
        """Save a draft. It replaces an earlier draft that wasn't posted, unless it's
        the same one again, after a crash."""
        old = self.draft_introduction(user_id)
        if old and (old.channel_id, old.text) == (channel_id, text):
            return old.id
        with self.transaction() as db:
            db.execute(
                "UPDATE introductions SET state = 'discarded' "
                "WHERE user_id = ? AND state = 'draft'",
                (user_id,),
            )
            cursor = db.execute(
                "INSERT INTO introductions (user_id, channel_id, text, created_at) "
                "VALUES (?, ?, ?, ?)",
                (user_id, channel_id, text, self._stamp()),
            )
        return int(cursor.lastrowid or 0)

    def introduction(self, introduction_id: int) -> Introduction | None:
        row = self._one("SELECT * FROM introductions WHERE id = ?", introduction_id)
        return _introduction(row) if row else None

    def draft_introduction(self, user_id: str) -> Introduction | None:
        """The draft waiting for a press, if there is one."""
        row = self._one(
            "SELECT * FROM introductions WHERE user_id = ? AND state = 'draft'", user_id
        )
        return _introduction(row) if row else None

    def has_introduced(self, user_id: str) -> bool:
        return bool(
            self._one(
                "SELECT 1 FROM introductions WHERE user_id = ? "
                "AND state IN ('posting', 'posted')",
                user_id,
            )
        )

    def move_introduction(self, introduction_id: int, *, old: str, new: str) -> bool:
        """Change a draft's state, unless something else already did."""
        done = self._run(
            "UPDATE introductions SET state = ? WHERE id = ? AND state = ?",
            new,
            introduction_id,
            old,
        )
        return done.rowcount == 1

    def add_feedback(self, *, message_key: str, user_id: str, good: bool) -> None:
        self._run(
            "INSERT INTO feedback VALUES (?, ?, ?, ?) ON CONFLICT (message_key, user_id) "
            "DO UPDATE SET good = excluded.good, created_at = excluded.created_at",
            message_key,
            user_id,
            good,
            self._stamp(),
        )

    def feedback_since(self, since: datetime) -> tuple[int, int]:
        """(good, bad) since then."""
        row = self._one(
            "SELECT coalesce(sum(good), 0) AS good, count(*) AS n FROM feedback "
            "WHERE created_at > ?",
            _text(since),
        )
        assert row is not None
        return int(row["good"]), int(row["n"]) - int(row["good"])

    # --- Housekeeping ----------------------------------------------------------

    def clean_up(self) -> None:
        """Forget what was said after 90 days, and finished jobs after 30."""
        now = self._now()
        with self.transaction() as db:
            for table in ("messages", "thread_messages"):
                db.execute(
                    f"DELETE FROM {table} WHERE created_at < ?",
                    (_text(now - timedelta(days=90)),),
                )
            db.execute(
                "DELETE FROM questions WHERE answer IS NOT NULL AND created_at < ?",
                (_text(now - timedelta(days=90)),),
            )
            db.execute(
                "DELETE FROM introductions WHERE state != 'posted' AND created_at < ?",
                (_text(now - timedelta(days=90)),),
            )
            db.execute(
                "UPDATE introductions SET text = '' WHERE created_at < ?",
                (_text(now - timedelta(days=90)),),
            )
            db.execute(
                "DELETE FROM reminders WHERE state = 'sent' AND due_at < ?",
                (_text(now - timedelta(days=90)),),
            )
            month_ago = _text(now - timedelta(days=30))
            db.execute("DELETE FROM plugin_calls WHERE created_at < ?", (month_ago,))
            db.execute(
                "DELETE FROM inbox WHERE status NOT IN ('waiting', 'running', 'held') "
                "AND created_at < ?",
                (month_ago,),
            )
            db.execute("DELETE FROM posts WHERE created_at < ?", (month_ago,))

    def _back_up_before_update(self, version: int) -> None:
        folder = self._path.parent / "backups"
        self.back_up(folder / f"before-update-{version}-{self._now():%Y-%m-%d}.db")

    def back_up(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.set("backed_up_at", self._stamp())
        part = path.with_suffix(".part")
        target = sqlite3.connect(part)
        try:
            self._db.backup(target)
        finally:
            target.close()
        part.replace(path)


_PERSON_COLUMNS = frozenset(
    [
        "name",
        "time_zone",
        "state",
        "channel_id",
        "role",
        "language",
        "facts",
        "last_heard_at",
        "check_ins",
        "checked_in_at",
        "check_ins_off",
        "joined_at",
        "finished_at",
        "forget_before",
        "playbook",
        "playbook_left",
    ]
)

_SLOTS = (
    "SELECT s.*, count(b.user_id) AS booked FROM slots s "
    "LEFT JOIN bookings b ON b.slot_id = s.id"
)


def _newest(rows: list[sqlite3.Row], max_chars: int) -> list[dict[str, str]]:
    """As many as fit, given the newest first. Returns them in order."""
    kept = []
    for row in rows:
        max_chars -= len(row["text"])
        if max_chars < 0:
            break
        kept.append({"role": row["role"], "content": row["text"]})
    return kept[::-1]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _vector_id(title: str, text: str) -> str:
    """The same for the same text, in the form of a UUID, which every database takes."""
    return str(uuid.UUID(hashlib.sha256(f"{title}\0{text}".encode()).hexdigest()[:32]))


def _plugin_call(row: sqlite3.Row) -> PluginCall:
    return PluginCall(
        id=row["id"],
        user_id=row["user_id"],
        server=row["server"],
        tool=row["tool"],
        pin=row["pin"],
        arguments=json.loads(row["arguments"]),
        state=row["state"],
        created_at=_moment(row["created_at"]),
        asked_in=row["asked_in"],
    )


def _marks(values: list[Any]) -> str:
    return ", ".join("?" * len(values))


def _passage(row: sqlite3.Row) -> Passage:
    return Passage(
        id=row["id"],
        text=row["text"],
        title=row["title"],
        url=row["url"],
        page=row["page"],
        kind=row["kind"],
    )


def any_of(words: list[str]) -> str:
    return " OR ".join(f'"{w}"' for w in words)


def search_words(query: str) -> list[str]:
    """The words worth searching for, without repeats."""
    words = re.findall(r"\w+", query.lower())
    return list(dict.fromkeys(w for w in words if w not in _STOP_WORDS))[:40]


def _text(moment: datetime) -> str:
    """Times are saved in UTC at a fixed width, so they sort as text."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _time(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text) if text else None


def _moment(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _column(value: Any) -> Any:
    if isinstance(value, datetime):
        return _text(value)
    if isinstance(value, list | tuple):
        return json.dumps(list(value))
    return value


def _job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        key=row["key"],
        user_id=row["user_id"],
        kind=row["kind"],
        payload=json.loads(row["payload"]),
        status=row["status"],
        tries=row["tries"],
        reply=row["reply"],
    )


def _person(row: sqlite3.Row) -> Person:
    return Person(
        user_id=row["user_id"],
        name=row["name"],
        time_zone=row["time_zone"],
        state=PersonState(row["state"]),
        channel_id=row["channel_id"],
        role=row["role"],
        language=row["language"],
        facts=tuple(json.loads(row["facts"])),
        last_heard_at=_time(row["last_heard_at"]),
        check_ins=row["check_ins"],
        checked_in_at=_time(row["checked_in_at"]),
        check_ins_off=bool(row["check_ins_off"]),
        joined_at=_time(row["joined_at"]),
        finished_at=_time(row["finished_at"]),
        forget_before=_time(row["forget_before"]),
        playbook=row["playbook"],
        playbook_left=row["playbook_left"],
    )


def _slot(row: sqlite3.Row) -> Slot:
    return Slot(
        id=row["id"],
        starts_at=_moment(row["starts_at"]),
        minutes=row["minutes"],
        place=row["place"],
        capacity=row["capacity"],
        booked=row["booked"],
    )


def _question(row: sqlite3.Row) -> Question:
    return Question(
        id=row["id"],
        user_id=row["user_id"],
        text=row["text"],
        created_at=_moment(row["created_at"]),
        answer=row["answer"],
        answered_by=row["answered_by"],
    )


def _reminder(row: sqlite3.Row) -> Reminder:
    return Reminder(row["id"], row["user_id"], row["text"], _moment(row["due_at"]))


def _introduction(row: sqlite3.Row) -> Introduction:
    return Introduction(
        row["id"], row["user_id"], row["channel_id"], row["text"], row["state"]
    )
