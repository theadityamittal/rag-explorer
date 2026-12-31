"""Vectors in Chroma, on the same computer or wherever it runs.

Asked over HTTP rather than through its library, which would bring 28 more packages.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sherpa.vectors.base import TIMEOUT, OverHTTP, older_spaces

if TYPE_CHECKING:
    from collections.abc import Collection

    from sherpa.vectors.base import Vector

_COLLECTIONS = "/api/v2/tenants/default_tenant/databases/default_database/collections"
_PAGE = 1000


class Chroma(OverHTTP):
    kind = "Chroma"

    def __init__(self, url: str, space: str, *, api_key: str = "") -> None:
        super().__init__(
            url,
            {"Authorization": f"Bearer {api_key}", "X-Chroma-Token": api_key}
            if api_key
            else {},
        )
        self._space = space
        self._id = ""  # Chroma's own name for the space

    def ids(self) -> set[str]:
        found: set[str] = set()
        while True:
            page = self._in_space(
                "get", {"include": [], "limit": _PAGE, "offset": len(found)}
            )
            if not page or not page["ids"]:
                return found
            found.update(page["ids"])

    def add(self, vectors: dict[str, Vector]) -> None:
        if not self._id:
            made = self._ask(
                "POST",
                _COLLECTIONS,
                {
                    "name": self._space,
                    "get_or_create": True,
                    "configuration": {"hnsw": {"space": "cosine"}},
                },
            )
            self._id = made["id"]
        self._in_space(
            "upsert",
            {"ids": [*vectors], "embeddings": [list(v) for v in vectors.values()]},
        )

    def delete(self, ids: Collection[str]) -> None:
        if ids:
            self._in_space("delete", {"ids": [*ids]})

    def nearest(self, vector: Vector, limit: int) -> dict[str, float]:
        found = self._in_space(
            "query",
            {
                "query_embeddings": [list(vector)],
                "n_results": limit,
                "include": ["distances"],
            },
            timeout=TIMEOUT,
        )
        if not found:
            return {}
        return {
            i: 1 - distance
            for i, distance in zip(found["ids"][0], found["distances"][0], strict=True)
        }

    def drop(self) -> None:
        self._remove(self._space)
        self._id = ""

    def drop_older(self) -> None:
        names = [c["name"] for c in self._ask("GET", _COLLECTIONS)]
        for name in older_spaces(names, self._space):
            self._remove(name)

    def _remove(self, name: str) -> None:
        self._ask("DELETE", f"{_COLLECTIONS}/{name}", missing_is_fine=True)

    def _in_space(self, what: str, body: dict[str, Any], **options: Any) -> Any:
        if not self._id:
            known = self._ask(
                "GET", f"{_COLLECTIONS}/{self._space}", missing_is_fine=True, **options
            )
            if known is None:
                return None
            self._id = known["id"]
        answer = self._ask(
            "POST",
            f"{_COLLECTIONS}/{self._id}/{what}",
            body,
            missing_is_fine=True,
            **options,
        )
        if answer is None:  # somebody removed it, so the next one looks again
            self._id = ""
        return answer
