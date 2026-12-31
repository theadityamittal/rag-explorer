"""Playbooks: how a coordinator wants a situation handled, in a Markdown file.

    # A shift can't be covered
    Use when: a volunteer can't make their shift, or is running late

    1. Say it's no problem, and thank them for telling us.
    2. Ask which day and which shift.
    3. Offer to pass it to a coordinator.

A playbook only steers the tools that are there anyway. It's not code.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from sherpa.store import search_words

if TYPE_CHECKING:
    from pathlib import Path

    from sherpa.agent.tools.base import Turn
    from sherpa.models import Playbook
    from sherpa.store import Store

logger = logging.getLogger(__name__)

MOST = 20
MAX_CHARS = 4000
STAYS_FOR = 3  # messages after the one it was picked for
SAME_WORDS = 2  # that a message must share with it, when search is by words alone


class PlaybookError(Exception):
    """It can't be used, with words for whoever wrote it."""


def read(text: str, *, file_name: str) -> tuple[str, str, str]:
    """(name, when to use it, the steps)"""
    text = text.replace("\r\n", "\n").strip()
    if len(text) > MAX_CHARS:
        raise PlaybookError(f"it's longer than {MAX_CHARS:,} characters")
    title = re.match(r"#+ +(.+)\n", text)
    name = title[1].strip() if title else re.sub(r"\.\w+$", "", file_name)
    rest = text[title.end() :] if title else text
    when = re.search(r"^\**use when:?\** *(.+)$", rest, re.M | re.I)
    if not when:
        raise PlaybookError(
            "it needs a line like “Use when: a volunteer can't make their shift”"
        )
    steps = (rest[: when.start()] + rest[when.end() :]).strip()
    if not steps:
        raise PlaybookError("there are no steps in it")
    return name[:80], when[1].strip(" *")[:300], steps


def save(store: Store, text: str, *, file_name: str, origin: str = "slack") -> str:
    """Keep a playbook, or replace the one with the same name. Returns its name."""
    name, use_when, steps = read(text, file_name=file_name)
    others = [p for p in store.playbooks() if p.name != name]
    if len(others) >= MOST:
        raise PlaybookError(f"there are {MOST} already, and that's the most")
    store.save_playbook(name=name, use_when=use_when, text=steps, origin=origin)
    return name


def read_folder(store: Store, folder: Path) -> None:
    """Make the playbooks from a folder match what's in it."""
    there = set()
    for path in sorted(folder.glob("*.md")) if folder.exists() else []:
        try:
            there.add(
                save(store, path.read_text(), file_name=path.name, origin="folder")
            )
        except (PlaybookError, OSError, UnicodeDecodeError) as e:
            logger.warning("Left out the playbook %s: %s", path.name, e)
    for playbook in store.playbooks():
        if playbook.origin == "folder" and playbook.name not in there:
            store.remove_playbook(playbook.id)


def for_message(turn: Turn, message: str) -> Playbook | None:
    """The one to follow now: a new one that clearly fits, or the last one still."""
    if not turn.is_private:
        return None
    known = turn.store.playbooks()
    if not known:
        return None
    person = turn.person
    picked, left = _best(turn, message, known), STAYS_FOR
    if picked is None and person.playbook_left > 0:
        picked = next((p for p in known if p.name == person.playbook), None)
        left = person.playbook_left - 1
    if picked:
        turn.store.update_person(
            person.user_id, playbook=picked.name, playbook_left=left
        )
    return picked


def _best(turn: Turn, message: str, known: list[Playbook]) -> Playbook | None:
    about = [f"{p.name}. {p.use_when}" for p in known]
    near = turn.search.closest(message, about, is_sure=True)
    if near is not None:
        return known[near[0][0]] if near else None
    said = set(search_words(message))
    shared = [len(said & set(search_words(a))) for a in about]
    most = max(shared)
    return known[shared.index(most)] if most >= SAME_WORDS else None
