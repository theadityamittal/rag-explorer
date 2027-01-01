"""Bring an older database up to date.

Each file in ``migrations`` is one step, numbered from 1. To change the database, add
the next one and never touch those before it: somebody has run them already.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from importlib.resources import files
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

logger = logging.getLogger(__name__)


class NewerDatabaseError(Exception):
    """The database was made by a later Sherpa than this one."""


def steps() -> list[tuple[int, str]]:
    """(number, SQL) of every step, in order."""
    found = [
        (int(f.name.split("_")[0]), f.read_text())
        for f in files("sherpa").joinpath("migrations").iterdir()
        if f.name.endswith(".sql")
    ]
    found.sort()
    assert [n for n, _ in found] == list(range(1, len(found) + 1)), "a step is missing"
    return found


def bring_up_to_date(path: Path, *, back_up: Callable[[int], object]) -> None:
    """Run the steps this database hasn't had. Each one happens whole or not at all.

    ``back_up`` is called with the version it's leaving, before anything changes. A
    new, empty database needs none.
    """
    with closing(sqlite3.connect(path, isolation_level=None, timeout=10)) as db:
        version = int(db.execute("PRAGMA user_version").fetchone()[0])
        known = steps()
        if version > len(known):
            raise NewerDatabaseError(
                f"{path} was last used by a newer Sherpa (version {version} of the "
                f"database, and this one knows {len(known)}). Update Sherpa, or go "
                "back to a backup from before the update with: sherpa restore"
            )
        if version == len(known):
            return
        if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            back_up(version)
        for number, sql in known[version:]:
            try:
                db.executescript(
                    f"BEGIN IMMEDIATE;\n{sql}\nPRAGMA user_version = {number};\nCOMMIT;"
                )
            except sqlite3.Error:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        # A new one is nothing to tell, and the test of a model makes dozens
        level = logging.INFO if version else logging.DEBUG
        logger.log(level, "The database is at version %d, from %d", len(known), version)
