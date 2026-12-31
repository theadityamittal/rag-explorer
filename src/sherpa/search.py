"""Find the passages that answer a question, by meaning and by words.

Meaning finds "where do I leave my car?" in a passage about parking, in any language.
Words find names and codes, and are what's left when the search model is away. The
passages live in Sherpa's own file. Vectors are a copy that can be made again, so one
step, ``fill``, covers adding, deleting, a new search model and a new database: it
makes the vectors match the passages.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import replace
from importlib.resources import files
from math import sqrt, sumprod
from statistics import median
from typing import TYPE_CHECKING

from sherpa.ai.search_models import Passage as Text
from sherpa.store import any_of, search_words

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sherpa.ai.search_models import SearchModel
    from sherpa.models import Passage
    from sherpa.store import Store
    from sherpa.vectors import VectorStore

logger = logging.getLogger(__name__)

MEANING, WORDS = 0.9, 0.1  # how much each counts. See docs/design
CANDIDATES = 50
KEPT = 200  # vectors of short texts that come again and again
TEXTS = 100  # messages of a conversation that are compared by meaning
FILL_AT_ONCE = 200  # passages in one job
WAIT = 2.0  # seconds for a question's vector, before words alone answer
WAIT_TO_LOAD = 15.0  # when the model may have to be loaded first
UNLOADED_AFTER = 300.0
REST = 60.0  # after a failure
LONGEST_REST = 1800.0
SURE_MARGIN = 0.05


class Search:
    """Without a model it goes by words alone, and says so nowhere."""

    def __init__(
        self,
        store: Store,
        model: SearchModel | None = None,
        connect: Callable[[str], VectorStore] | None = None,
        *,
        where: str = "",
        is_allowed: Callable[[], bool] = lambda: True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = store
        self._model = model
        self._is_allowed = is_allowed
        self._clock = clock
        self._lock = threading.Lock()
        self._resting_until = 0.0
        self._last_used = -UNLOADED_AFTER
        self._fill_rest, self._no_fill_before = REST, 0.0
        self._kept: dict[str, list[float]] = {}
        if model and connect:
            self._vectors = connect(f"sherpa_{store.own_name()}_{_short(model.name)}")
            self._key = _short(f"{where} {model.name}")

    # --- Finding ---------------------------------------------------------------

    def find(self, query: str, limit: int = 6) -> list[Passage]:
        """The passages that fit best. Those that may only be related say so."""
        limits = self._limits()
        if limits is None:
            return self._store.search(query, limit)
        try:
            near = self._nearest(query)
        except Exception as e:
            logger.warning("Searching by words alone for a minute: %s", e)
            self._note(str(e))
            with self._lock:
                self._resting_until = self._clock() + REST
            return self._store.search(query, limit)
        if not near:  # somebody emptied the database, so fill it again
            self._store.set("search", {})
            return self._store.search(query, limit)
        low, high = limits

        by_words = self._store.search_scored(query, CANDIDATES)
        best = max((score for _, score in by_words), default=0) or 1
        words = {p.id: score / best for p, score in by_words}
        passages = {p.id: p for p, _ in by_words}
        similarity: dict[int, float] = {}
        for vector_id, passage in self._store.passages_of(list(near)).items():
            passages[passage.id] = passage
            similarity[passage.id] = near[vector_id]
        for passage_id in self._store.without_vector(self._key, list(words)):
            similarity.setdefault(passage_id, low)  # too new, so go by its words

        rare = self._store.with_rare_words(query)
        scored = []
        for i, passage in passages.items():
            close = similarity.get(i, 0.0)
            is_sure = close >= high or i in rare
            if is_sure or close >= low:
                score = MEANING * close + WORDS * words.get(i, 0.0)
                scored.append((score, replace(passage, is_sure=is_sure)))
        scored.sort(key=lambda s: s[0], reverse=True)
        return [p for _, p in scored[:limit]]

    def _limits(self) -> tuple[float, float] | None:
        """How near a passage has to be. None means that words alone must do."""
        if not self._model or not self._is_allowed():
            return None
        with self._lock:
            if self._clock() < self._resting_until:
                return None
        saved = self._store.get("search", {})
        if saved.get("key") != self._key or "low" not in saved:
            return None
        return saved["low"], saved["high"]

    def _nearest(self, query: str) -> dict[str, float]:
        assert self._model
        with self._lock:
            is_loaded = self._clock() - self._last_used < UNLOADED_AFTER
        vector = self._model.embed_question(
            query, timeout=WAIT if is_loaded else WAIT_TO_LOAD
        )
        with self._lock:
            self._last_used = self._clock()
        return self._vectors.nearest(vector, CANDIDATES)

    def nearest_texts(self, texts: list[str], query: str, limit: int) -> list[int]:
        """Which of these come nearest to the query. Nothing is saved."""
        limits = self._limits()
        if limits is None or not texts:
            return []
        assert self._model
        start = max(0, len(texts) - TEXTS)
        try:
            question = _unit(self._model.embed_question(query, timeout=WAIT_TO_LOAD))
            vectors = self._model.embed_passages([Text("", t) for t in texts[start:]])
        except Exception as e:
            logger.warning("Couldn't look back by meaning: %s", e)
            return []
        scored = [
            (sumprod(question, _unit(v)), start + i) for i, v in enumerate(vectors)
        ]
        near = heapq.nlargest(limit, scored)
        return [i for score, i in near if score >= limits[0]]

    def closest(
        self, query: str, texts: list[str], *, is_sure: bool = False
    ) -> list[tuple[int, float]] | None:
        """These few texts, nearest to the query first. They're remembered, since the
        same ones come again with every message.

        ``is_sure`` leaves out those that may only be related. None means that search
        by meaning is off.
        """
        limits = self._limits()
        if limits is None:
            return None
        assert self._model
        try:
            if new := [t for t in texts if t not in self._kept]:
                made = self._model.embed_passages([Text("", t) for t in new])
                if len(self._kept) > KEPT:
                    self._kept.clear()
                self._kept.update(zip(new, map(_unit, made), strict=True))
            question = _unit(self._model.embed_question(query, timeout=WAIT_TO_LOAD))
            scored = [
                (i, sumprod(question, self._kept[t])) for i, t in enumerate(texts)
            ]
        except Exception as e:
            logger.warning("Couldn't compare by meaning: %s", e)
            return None
        if is_sure:
            scored = [s for s in scored if s[1] >= limits[1]]
        return sorted(scored, key=lambda s: s[1], reverse=True)

    # --- Filling ---------------------------------------------------------------

    def needs_filling(self) -> bool:
        if not self._model or not self._is_allowed():
            return False
        if self._clock() < self._no_fill_before:
            return False
        return bool(self._store.get("search", {}).get("filled") != self._state())

    def _state(self) -> str:
        """Changes whenever a passage comes or goes."""
        return f"{self._key} {self._store.passages_state()}"

    def fill(self) -> bool:
        """Do a part of the work. True means there's more to do.

        A failure isn't one for the people who wait for answers: words still find
        things. So it rests, a little longer each time, and tries again.
        """
        if not self.needs_filling():
            return False
        try:
            is_done = self._fill()
        except Exception as e:
            logger.warning("Couldn't prepare the search by meaning: %s", e)
            self._note(str(e))
            self._no_fill_before = self._clock() + self._fill_rest
            self._fill_rest = min(self._fill_rest * 2, LONGEST_REST)
            return False
        self._fill_rest = REST
        self._note("")
        return not is_done

    def _fill(self) -> bool:
        assert self._model
        state, last_id = self._state(), self._store.last_passage()
        wanted = self._store.texts()
        there = self._vectors.ids()
        missing = [i for i in wanted if i not in there]
        batch = missing[:FILL_AT_ONCE]
        if batch:
            made = self._model.embed_passages([Text(*wanted[i]) for i in batch])
            self._vectors.add(dict(zip(batch, made, strict=True)))
        if len(missing) > len(batch):
            return False
        self._vectors.delete(there - wanted.keys())
        limits = self._measure() if wanted else {}
        self._store.mark_vectors(self._key, last_id)
        self._store.set("search", {"key": self._key, "filled": state, **limits})
        self._vectors.drop_older()
        if missing or there:
            logger.info("Search by meaning is ready, with %d passages", len(wanted))
        return True

    def _measure(self) -> dict[str, float]:
        """How near this handbook comes to questions it doesn't answer.

        That depends on the model and on what's in the handbook, so no fixed number
        would do. A passage as near as their middle may be related. One that's nearer
        than all of them has an answer, more likely than not.
        """
        assert self._model
        nearest = []
        for question in _unanswered():
            vector = self._model.embed_question(question, timeout=WAIT_TO_LOAD)
            nearest.append(max(self._vectors.nearest(vector, 1).values()))
        self._last_used = self._clock()
        return {"low": median(nearest), "high": max(nearest) + SURE_MARGIN}

    def _note(self, problem: str) -> None:
        """Keep the last problem where the Home tab and ``sherpa status`` find it."""
        if self._store.get("search_problem", "") != problem:
            self._store.set("search_problem", problem)

    def is_by_meaning(self) -> bool:
        return self._limits() is not None


def _unanswered() -> list[str]:
    found: list[str] = json.loads(
        files("sherpa.knowledge").joinpath("unanswered.json").read_text()
    )
    return found


def best_by_words(texts: list[str], query: str, limit: int) -> list[int]:
    """Which of these fit the words best, from an index that's made on the spot."""
    words = search_words(query)
    if not texts or not words:
        return []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE VIRTUAL TABLE said USING fts5 "
            "(text, tokenize = 'porter unicode61 remove_diacritics 2')"
        )
        db.executemany("INSERT INTO said (rowid, text) VALUES (?, ?)", enumerate(texts))
        found = db.execute(
            "SELECT rowid FROM said WHERE said MATCH ? ORDER BY bm25(said) LIMIT ?",
            (any_of(words), limit),
        )
        return [i for (i,) in found]


def _unit(vector: Sequence[float]) -> list[float]:
    length = sqrt(sumprod(vector, vector)) or 1.0
    return [x / length for x in vector]


def _short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]
