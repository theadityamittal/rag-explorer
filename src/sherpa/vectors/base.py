"""What a place for vectors has to do."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

import httpx

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Set as AbstractSet

Vector = Sequence[float]

TIMEOUT = 2.0  # seconds for a search. Keywords answer when it takes longer
SLOW_TIMEOUT = 30.0  # for filling, when nobody waits


class VectorStoreError(Exception):
    """It can't be used, with words for whoever runs Sherpa."""


class VectorStore(Protocol):
    """Vectors under an id, and nothing else: the text never leaves Sherpa's own file.

    All of it can be made again from that file, so nothing here needs a backup.
    """

    def ids(self) -> AbstractSet[str]:
        """Everything in this space. Empty if there's no such space yet."""

    def add(self, vectors: dict[str, Vector]) -> None:
        """Add them. One that's there already is replaced."""

    def delete(self, ids: Collection[str]) -> None: ...

    def nearest(self, vector: Vector, limit: int) -> dict[str, float]:
        """The ids of the nearest ones, with their cosine similarity."""

    def drop(self) -> None:
        """Remove this whole space."""

    def drop_older(self) -> None:
        """Remove this Sherpa's other spaces, left by an earlier search model."""


class OverHTTP:
    """Shared by the stores that are asked over HTTP."""

    kind = ""

    def __init__(self, url: str, headers: dict[str, str]) -> None:
        self._http = httpx.Client(
            base_url=url.rstrip("/"), headers=headers, timeout=SLOW_TIMEOUT
        )

    def _ask(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        timeout: float = SLOW_TIMEOUT,
        missing_is_fine: bool = False,
    ) -> Any:
        """The answer, or None when there's no such thing and that's fine."""
        try:
            response = self._http.request(method, path, json=body, timeout=timeout)
        except httpx.HTTPError as e:
            raise VectorStoreError(
                f"{self.kind} can't be reached: {type(e).__name__}"
            ) from e
        if response.status_code == 404 and missing_is_fine:
            return None
        if response.status_code >= 400:
            raise VectorStoreError(
                f"{self.kind} answered {response.status_code}: {response.text[:200]}"
            )
        return response.json() if response.content else None


def older_spaces(names: list[str], space: str) -> list[str]:
    """Those with the same owner. A space is called ``sherpa_<owner>_<model>``."""
    owner = space.rsplit("_", 1)[0] + "_"
    return [n for n in names if n.startswith(owner) and n != space]
