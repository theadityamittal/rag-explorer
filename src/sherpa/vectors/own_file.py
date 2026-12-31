"""Vectors in the file Sherpa already has. Nothing to install or to run.

Every search reads all of them. With 3,000 that takes about 25 milliseconds, less than
making the question's own vector.
"""

from __future__ import annotations

import heapq
from array import array
from math import sqrt, sumprod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Set as AbstractSet

    from sherpa.store import Store
    from sherpa.vectors.base import Vector


class OwnFile:
    def __init__(self, store: Store, space: str) -> None:
        self._store = store
        self._space = space

    def ids(self) -> AbstractSet[str]:
        return self._store.vector_ids(self._space)

    def add(self, vectors: dict[str, Vector]) -> None:
        self._store.add_vectors(
            self._space, {i: _packed(v) for i, v in vectors.items()}
        )

    def delete(self, ids: Collection[str]) -> None:
        self._store.delete_vectors(self._space, ids)

    def nearest(self, vector: Vector, limit: int) -> dict[str, float]:
        question = array("f", _unit(vector))
        scores = (
            (sumprod(question, array("f", packed)), i)
            for i, packed in self._store.vectors(self._space)
        )
        return {i: score for score, i in heapq.nlargest(limit, scores)}

    def drop(self) -> None:
        self.delete(self.ids())

    def drop_older(self) -> None:
        self._store.drop_other_vectors(self._space)


def _unit(vector: Vector) -> list[float]:
    length = sqrt(sumprod(vector, vector)) or 1.0
    return [x / length for x in vector]


def _packed(vector: Vector) -> bytes:
    return array("f", _unit(vector)).tobytes()
