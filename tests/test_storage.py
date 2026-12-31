"""The database: updates, and what happens to data on the way."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from sherpa import migrate
from sherpa.migrate import NewerDatabaseError, steps
from sherpa.scheduler import Scheduler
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
