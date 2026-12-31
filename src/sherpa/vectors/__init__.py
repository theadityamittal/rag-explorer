"""Where the vectors for search by meaning live.

To add another database, write a class with the methods of ``VectorStore``, add it to
``STORES``, and run ``pytest tests/test_vectors.py`` against a real one. The tests are
the same for all of them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sherpa.vectors.base import Vector, VectorStore, VectorStoreError
from sherpa.vectors.chroma import Chroma
from sherpa.vectors.own_file import OwnFile
from sherpa.vectors.postgres import Postgres
from sherpa.vectors.qdrant import Qdrant

if TYPE_CHECKING:
    from sherpa.settings import Settings
    from sherpa.store import Store

__all__ = [
    "STORES",
    "Vector",
    "VectorStore",
    "VectorStoreError",
    "check_settings",
    "vector_store",
]

STORES: dict[str, type[Chroma] | type[Qdrant] | type[Postgres]] = {
    "chroma": Chroma,
    "qdrant": Qdrant,
    "postgres": Postgres,
}


def check_settings(settings: Settings) -> None:
    """Say what's wrong with the settings, if anything."""
    kind = settings.vector_store
    if not kind:
        return
    if kind not in STORES:
        names = ", ".join(STORES)
        raise VectorStoreError(
            f"VECTOR_STORE must be one of: {names}, or empty for Sherpa's own file"
        )
    if not settings.vector_store_url:
        raise VectorStoreError(f"VECTOR_STORE_URL is missing: where your {kind} is")


def vector_store(settings: Settings, store: Store, space: str) -> VectorStore:
    """The one in the settings.

    ``space`` names a set of vectors that belong together: one Sherpa's, from one
    search model.
    """
    check_settings(settings)
    if not settings.vector_store:
        return OwnFile(store, space)
    return STORES[settings.vector_store](
        settings.vector_store_url, space, api_key=settings.vector_store_api_key
    )
