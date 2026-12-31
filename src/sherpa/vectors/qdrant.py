"""Vectors in Qdrant, self-hosted or its cloud."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sherpa.vectors.base import TIMEOUT, OverHTTP, older_spaces

if TYPE_CHECKING:
    from collections.abc import Collection

    from sherpa.vectors.base import Vector

_PAGE = 1000


class Qdrant(OverHTTP):
    kind = "Qdrant"

    def __init__(self, url: str, space: str, *, api_key: str = "") -> None:
        super().__init__(url, {"api-key": api_key} if api_key else {})
        self._space = space
        self._path = f"/collections/{space}"

    def ids(self) -> set[str]:
        found: set[str] = set()
        start = None
        while True:
            page = self._ask(
                "POST",
                f"{self._path}/points/scroll",
                {
                    "limit": _PAGE,
                    "with_payload": False,
                    "with_vector": False,
                    **({"offset": start} if start is not None else {}),
                },
                missing_is_fine=True,
            )
            if page is None:
                return found
            found.update(str(p["id"]) for p in page["result"]["points"])
            start = page["result"]["next_page_offset"]
            if start is None:
                return found

    def add(self, vectors: dict[str, Vector]) -> None:
        if not vectors:
            return
        if self._ask("GET", self._path, missing_is_fine=True) is None:
            size = len(next(iter(vectors.values())))
            self._ask(
                "PUT", self._path, {"vectors": {"size": size, "distance": "Cosine"}}
            )
        self._ask(
            "PUT",
            f"{self._path}/points?wait=true",
            {"points": [{"id": i, "vector": list(v)} for i, v in vectors.items()]},
        )

    def delete(self, ids: Collection[str]) -> None:
        if ids:
            self._ask(
                "POST",
                f"{self._path}/points/delete?wait=true",
                {"points": [*ids]},
                missing_is_fine=True,
            )

    def nearest(self, vector: Vector, limit: int) -> dict[str, float]:
        found = self._ask(
            "POST",
            f"{self._path}/points/query",
            {"query": list(vector), "limit": limit, "params": {"exact": True}},
            timeout=TIMEOUT,
            missing_is_fine=True,
        )
        if found is None:
            return {}
        return {str(p["id"]): float(p["score"]) for p in found["result"]["points"]}

    def drop(self) -> None:
        self._ask("DELETE", self._path, missing_is_fine=True)

    def drop_older(self) -> None:
        known = self._ask("GET", "/collections")["result"]["collections"]
        for name in older_spaces([c["name"] for c in known], self._space):
            self._ask("DELETE", f"/collections/{name}", missing_is_fine=True)
