"""Vectors in a Postgres that has the pgvector extension.

It needs one more package: ``uv pip install '.[postgres]'``.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from sherpa.vectors.base import SLOW_TIMEOUT, TIMEOUT, VectorStoreError, older_spaces

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    from sherpa.vectors.base import Vector


class Postgres:
    """One table for each space. Rows are read one by one, so results are exact."""

    def __init__(self, url: str, space: str, *, api_key: str = "") -> None:  # noqa: ARG002
        self._url = url
        self._space = space  # made by Sherpa from letters, digits and underscores
        self._lock = threading.Lock()
        self._connection: Any = None

    @contextmanager
    def _db(self, *, timeout: float = SLOW_TIMEOUT) -> Iterator[Any]:
        """A cursor in a transaction. One at a time, and a lost connection is replaced."""
        try:
            import psycopg  # noqa: PLC0415
        except ImportError as e:
            raise VectorStoreError(
                "Postgres needs one more package: uv pip install '.[postgres]'"
            ) from e
        if not self._lock.acquire(timeout=timeout):
            raise VectorStoreError("Postgres is busy")
        try:
            if self._connection is None or self._connection.closed:
                try:
                    self._connection = psycopg.connect(self._url, connect_timeout=5)
                except psycopg.Error as e:
                    # Its own words can hold the address, and with it the password
                    raise VectorStoreError(
                        f"Postgres can't be reached: {type(e).__name__}. Is the "
                        "address right?"
                    ) from None
            try:
                with self._connection.transaction(), self._connection.cursor() as db:
                    db.execute(f"SET LOCAL statement_timeout = {int(timeout * 1000)}")
                    yield db
            except psycopg.OperationalError as e:
                self._connection.close()
                self._connection = None
                raise VectorStoreError(
                    f"Postgres can't be reached: {type(e).__name__}"
                ) from e
            except psycopg.Error as e:
                raise VectorStoreError(
                    f"Postgres refused: {str(e).splitlines()[0]}"
                ) from e
        finally:
            self._lock.release()

    def _exists(self, db: Any) -> bool:
        db.execute("SELECT to_regclass(%s)", (self._space,))
        return db.fetchone()[0] is not None

    def ids(self) -> set[str]:
        with self._db() as db:
            if not self._exists(db):
                return set()
            db.execute(f"SELECT id FROM {self._space}")
            return {row[0] for row in db.fetchall()}

    def add(self, vectors: dict[str, Vector]) -> None:
        if not vectors:
            return
        with self._db() as db:
            if not self._exists(db):
                size = len(next(iter(vectors.values())))
                db.execute("CREATE EXTENSION IF NOT EXISTS vector")
                db.execute(
                    f"CREATE TABLE IF NOT EXISTS {self._space} "
                    f"(id text PRIMARY KEY, vector vector({size}) NOT NULL)"
                )
            db.executemany(
                f"INSERT INTO {self._space} VALUES (%s, %s) "
                "ON CONFLICT (id) DO UPDATE SET vector = excluded.vector",
                [(i, _written(v)) for i, v in vectors.items()],
            )

    def delete(self, ids: Collection[str]) -> None:
        with self._db() as db:
            if ids and self._exists(db):
                db.execute(f"DELETE FROM {self._space} WHERE id = ANY(%s)", ([*ids],))

    def nearest(self, vector: Vector, limit: int) -> dict[str, float]:
        with self._db(timeout=TIMEOUT) as db:
            if not self._exists(db):
                return {}
            db.execute(
                f"SELECT id, 1 - (vector <=> %(v)s::vector) FROM {self._space} "
                "ORDER BY vector <=> %(v)s::vector LIMIT %(n)s",
                {"v": _written(vector), "n": limit},
            )
            return {i: float(score) for i, score in db.fetchall()}

    def drop(self) -> None:
        with self._db() as db:
            db.execute(f"DROP TABLE IF EXISTS {self._space}")

    def drop_older(self) -> None:
        with self._db() as db:
            db.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
            )
            for name in older_spaces([r[0] for r in db.fetchall()], self._space):
                db.execute(f"DROP TABLE IF EXISTS {name}")


def _written(vector: Vector) -> str:
    return "[" + ",".join(map(repr, map(float, vector))) + "]"
