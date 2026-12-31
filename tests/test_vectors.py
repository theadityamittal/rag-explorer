"""Every place for vectors does the same things.

Sherpa's own file is always tested. The others need one running, so name its address:

    TEST_CHROMA_URL=http://localhost:8000 TEST_QDRANT_URL=http://localhost:6333 \\
    TEST_POSTGRES_URL=postgresql://postgres:test@localhost/postgres \\
    pytest tests/test_vectors.py
"""

from __future__ import annotations

import os
import uuid
from math import isclose
from typing import TYPE_CHECKING

import pytest

from sherpa.settings import Settings
from sherpa.store import Store
from sherpa.vectors import STORES, VectorStoreError, vector_store

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from sherpa.vectors import VectorStore

    Connect = Callable[[str], VectorStore]

A, B, C = (str(uuid.UUID(int=n)) for n in (1, 2, 3))


@pytest.fixture(params=["", *STORES])
def connect(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Connect]:
    kind: str = request.param
    url = os.environ.get(f"TEST_{kind.upper()}_URL", "")
    if kind and not url:
        pytest.skip(f"no {kind} to test with")
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        vector_store=kind,
        vector_store_url=url,
    )
    store = Store(tmp_path / "sherpa.db")
    owner = uuid.uuid4().hex[:8]
    yield lambda model: vector_store(settings, store, f"sherpa_{owner}_{model}")
    if kind:  # nothing stays behind in somebody's database
        last = vector_store(settings, store, f"sherpa_{owner}_last")
        last.drop_older()


def test_removing_all_of_it(connect: Connect) -> None:
    vectors = connect("one")
    vectors.add({A: [1, 0]})
    vectors.drop()
    assert vectors.ids() == set()
    vectors.add({B: [1, 0]})
    assert vectors.ids() == {B}


def test_it_finds_the_nearest(connect: Connect) -> None:
    vectors = connect("one")
    assert vectors.ids() == set()
    assert vectors.nearest([1, 0, 0], 5) == {}

    vectors.add({A: [2, 0, 0], B: [1, 1, 0], C: [0, 0, 5]})
    assert vectors.ids() == {A, B, C}
    near = vectors.nearest([3, 0, 0], 2)
    assert list(near) == [A, B]
    assert isclose(near[A], 1, abs_tol=1e-4)
    assert isclose(near[B], 0.7071, abs_tol=1e-3)

    assert connect("one").ids() == {A, B, C}  # as after a restart


def test_adding_again_replaces_and_deleting_removes(connect: Connect) -> None:
    vectors = connect("one")
    vectors.delete([A])  # nothing there yet
    vectors.add({A: [1, 0, 0], B: [0, 1, 0]})
    vectors.add({A: [0, 0, 1]})
    assert list(vectors.nearest([0, 0, 1], 1)) == [A]
    vectors.delete([A, C])
    vectors.delete([])
    assert vectors.ids() == {B}


def test_another_search_model_starts_afresh(connect: Connect) -> None:
    connect("old").add({A: [1, 0]})
    new = connect("new")
    assert new.ids() == set()
    new.add({B: [0, 1, 0, 0]})  # vectors of another length
    new.drop_older()
    assert new.ids() == {B}
    assert connect("old").ids() == set()


def test_many(connect: Connect) -> None:
    vectors = connect("one")
    ids = [str(uuid.UUID(int=n)) for n in range(1, 2502)]
    for start in range(0, len(ids), 200):
        vectors.add({i: [1, int(i[-4:], 16)] for i in ids[start : start + 200]})
    assert vectors.ids() == set(ids)
    vectors.delete(ids[5:])
    assert vectors.ids() == set(ids[:5])


@pytest.mark.parametrize("kind", STORES)
@pytest.mark.parametrize(
    "wrong", ["postgresql://me:secret@127.0.0.1:9/x", "postgres//me:secret@host/x"]
)
def test_one_that_is_away(kind: str, wrong: str, tmp_path: Path) -> None:
    address = {"postgres": wrong}
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        vector_store=kind,
        vector_store_url=address.get(kind, "http://127.0.0.1:9"),
    )
    if kind == "postgres":
        pytest.importorskip("psycopg")
    away = vector_store(settings, Store(tmp_path / "sherpa.db"), "sherpa_a_b")
    with pytest.raises(VectorStoreError) as problem:
        away.ids()
    assert "can't be reached" in str(problem.value)
    assert "secret" not in str(problem.value)


def test_settings_that_cannot_work(tmp_path: Path) -> None:
    store = Store(tmp_path / "sherpa.db")
    for values, words in (
        ({"vector_store": "excel"}, "must be one of: chroma, qdrant, postgres"),
        ({"vector_store": "qdrant"}, "VECTOR_STORE_URL is missing"),
    ):
        settings = Settings(_env_file=None, **values)  # type: ignore[call-arg, arg-type]
        with pytest.raises(VectorStoreError, match=words):
            vector_store(settings, store, "sherpa_a_b")
