"""Does the search find the right passage?

54 questions about a made-up handbook of 38 passages: in its own words, in other words,
in other languages, and some that it doesn't answer. ``sherpa eval --search`` runs them
with the search model in the settings. No chat model takes part.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections import defaultdict
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sherpa.search import Search
from sherpa.store import Store
from sherpa.vectors.own_file import OwnFile

if TYPE_CHECKING:
    from sherpa.ai.search_models import SearchModel

NOT_THERE = "not there"
LOOKED_AT = 4  # passages the model is shown before it says a word


def handbook() -> dict[str, Any]:
    found: dict[str, Any] = json.loads(
        files("sherpa.evals").joinpath("search.json").read_text()
    )
    return found


def score(model: SearchModel | None) -> dict[str, dict[str, int]]:
    """For each kind of question: how many came first, were found, and so on."""
    book = handbook()
    kinds: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder) / "sherpa.db")
        for title, text in book["passages"].items():
            store.save_source(
                kind="website", name=title, title=title, passages=[(text, None)]
            )
        search = Search(store, model, lambda space: OwnFile(store, space))
        while search.fill():
            pass
        if model and not search.is_by_meaning():
            raise RuntimeError(store.get("search_problem"))
        for question in book["questions"]:
            started = time.perf_counter()
            found = search.find(question["ask"], LOOKED_AT)
            count = kinds[question["kind"]]
            count["milliseconds"] += round(1000 * (time.perf_counter() - started))
            count["asked"] += 1
            count["sure"] += any(p.is_sure for p in found)
            order = [p.title for p in found]
            count["found"] += question.get("finds") in order
            count["first"] += order[:1] == [question.get("finds")]
        store.close()
    return {k: dict(v) for k, v in kinds.items()}


def run_search_eval(model: SearchModel | None) -> int:
    scores = {"words alone": score(None)}
    if model:
        scores[f"with {model.name}"] = score(model)
    for name, kinds in scores.items():
        print(f"\n{name}\n")
        for kind, n in kinds.items():
            each = n["milliseconds"] / n["asked"]
            if kind == NOT_THERE:
                print(
                    f"  {kind:<20} {n['asked'] - n['sure']:>3} of {n['asked']} marked "
                    "as unsure or left out"
                )
            else:
                print(
                    f"  {kind:<20} {n['first']:>3} of {n['asked']} first, "
                    f"{n['found']} in the first {LOOKED_AT}, {each:.0f} ms each"
                )
    return 0
