"""The database: updates, and what happens to data on the way."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from sherpa import migrate
from sherpa.looking_after import health, pulse, restore, status
from sherpa.migrate import NewerDatabaseError, steps
from sherpa.scheduler import Scheduler
from sherpa.settings import Settings
from sherpa.store import Store

if TYPE_CHECKING:
    from pathlib import Path

NOW = datetime(2027, 1, 4, 17, tzinfo=UTC)


def version(path: Path) -> int:
    with closing(sqlite3.connect(path)) as db:
        return int(db.execute("PRAGMA user_version").fetchone()[0])


def old_database(path: Path) -> None:
    """As Sherpa left it before its databases had versions."""
    with closing(sqlite3.connect(path)) as db:
        db.executescript(steps()[0][1])
        db.execute("INSERT INTO people (user_id, name) VALUES ('UANA', 'Ana')")
        db.commit()


def test_an_old_database_keeps_its_data(tmp_path: Path) -> None:
    path = tmp_path / "sherpa.db"
    old_database(path)
    store = Store(path, now=lambda: NOW)
    person = store.person("UANA")
    assert person and person.name == "Ana"
    assert version(path) == len(steps())
    (backup,) = (tmp_path / "backups").glob("*.db")
    assert version(backup) == 0

    Store(path, now=lambda: NOW)  # nothing left to do, so no other backup
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1

    later = NOW + timedelta(days=9)
    Scheduler(store, now=lambda: later, backup_dir=tmp_path / "backups").look()
    assert not backup.exists()


def test_a_new_database_needs_no_backup(tmp_path: Path) -> None:
    Store(tmp_path / "sherpa.db")
    assert not (tmp_path / "backups").exists()


def test_a_newer_database_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "sherpa.db"
    Store(path).close()
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version = 999")
    with pytest.raises(NewerDatabaseError, match="Update Sherpa"):
        Store(path)


def test_a_step_that_fails_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "sherpa.db"
    Store(path).close()
    before = version(path)
    broken = "CREATE TABLE half (x); INSERT INTO nowhere VALUES (1);"
    known = [*steps(), (before + 1, broken)]
    monkeypatch.setattr(migrate, "steps", lambda: known)
    with pytest.raises(sqlite3.Error):
        Store(path)
    assert version(path) == before
    with closing(sqlite3.connect(path)) as db:
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'half'"
        ).fetchone()


# --- Backups and how it's doing ------------------------------------------------


def _settings(folder: Path) -> Settings:
    return Settings(_env_file=None, data_dir=folder)  # type: ignore[call-arg]


def test_going_back_keeps_deleted_people_deleted(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = Store(settings.database_path)
    for user, name in (("UANA", "Ana"), ("UBEN", "Ben")):
        store.add_person(user, name=name)
    store.update_person("UBEN", facts=["Has a van", "Likes tea"])
    store.set("caught_up_at", 1.0)
    store.add_job(key="old", user_id="UBEN", kind="message", payload={"text": "hi"})
    store.back_up(settings.backup_dir / "sherpa-2027-01-03.db")
    store.erase_person("UANA")
    store.forget_fact("UBEN", "Has a van")
    store.update_person("UBEN", name="Benjamin")
    store.close()

    assert "sherpa-2027-01-03.db" in restore(settings, "")[1]
    assert not restore(settings, "nothing.db")[0]
    worked, words = restore(settings, "sherpa-2027-01-03.db")
    assert worked, words
    back = Store(settings.database_path)
    ana, ben = back.person("UANA"), back.person("UBEN")
    assert ana and ben and (ana.name, ben.name) == ("", "Ben")
    assert ben.facts == ("Likes tea",)
    assert "van" not in (tmp_path / "deleted.jsonl").read_text()
    assert back.get("caught_up_at") > 1.0, "or old messages would be answered again"
    assert back.claim_job() is None
    back.close()

    (kept,) = settings.backup_dir.glob("replaced-*.db")
    assert restore(settings, kept.name)[0]  # and back again
    ben = Store(settings.database_path).person("UBEN")
    assert ben and ben.name == "Benjamin"


def test_status_and_health(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert health(settings, now=NOW) == (False, "It hasn't been started yet.")
    store = Store(settings.database_path, now=lambda: NOW)
    pulse(store, is_connected=True, now=NOW)
    assert health(settings, now=NOW + timedelta(minutes=2))[0]
    assert (
        "It last was 3 hours ago" in health(settings, now=NOW + timedelta(hours=3))[1]
    )
    pulse(store, is_connected=False, now=NOW)
    assert "not connected to Slack" in health(settings, now=NOW)[1]

    store.add_job(key="a", user_id="UANA", kind="message", payload={"text": "secret"})
    job = store.claim_job()
    assert job
    store.add_usage(job.id, tokens_in=1200, tokens_out=30, by="ollama/inkling")
    store.finish_job(job.id)
    kept = [dict(r) for r in store._all("SELECT * FROM inbox")]
    assert "secret" not in str(kept), "what was said goes once it's answered"
    words = status(settings, now=NOW)
    assert "1 answered or done, 0 failed" in words
    assert "ollama/inkling: 1 messages, 1,200 tokens in, 30 out" in words
    assert "secret" not in words
