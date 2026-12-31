"""Check a reply before anyone sees it.

Sources and links are the two things a model can make up convincingly, so neither is
taken on trust: a source must be a passage it was shown, and a web address must
appear somewhere in what it was shown.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sherpa.models import Passage

MAX_CHARS = 8000
SOURCES = "\n\n_From: "
EMPTY = "Sorry, I couldn't put an answer together. Could you ask that another way?"

_MARKS = re.compile(r"\s?\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\](?!\()")
_LINK = re.compile(r"\[([^\]]*)\]\((\S+?)\)")
_PING = re.compile(r"<!(\w+)[^>]*>")  # <!channel> would notify everyone
_SLACK_LINK = re.compile(r"<(https?://[^\s|>]+)\|([^>]*)>")
_ADDRESS = re.compile(r"(?<![\w(])<?(https?://[^\s<>)\]]+)>?")


def finish(text: str, *, passages: dict[int, Passage], shown: str) -> str:
    """Take out what can't be trusted and list the sources underneath."""
    cited: dict[int, Passage] = {}

    def note(match: re.Match[str]) -> str:
        for number in re.findall(r"\d+", match.group(1)):
            if int(number) in passages:
                cited[int(number)] = passages[int(number)]
        return ""

    body = _MARKS.sub(note, text)
    body = _SLACK_LINK.sub(r"[\2](\1)", body)
    body = _LINK.sub(lambda m: m[0] if _known(m[2], shown) else m[1], body)
    body = _ADDRESS.sub(
        lambda m: m[0] if _known(m[1], shown) else "(link removed)", body
    )
    body = _PING.sub(r"@\1", body).strip()[:MAX_CHARS]
    if not body:
        return EMPTY

    names = list(dict.fromkeys(_name(p) for p in cited.values()))
    return f"{body}{SOURCES}{' · '.join(names)}_" if names else body


def _known(address: str, shown: str) -> bool:
    return address.rstrip(".,;:!?\"'") in shown


def _name(passage: Passage) -> str:
    title = re.sub(r"[\[\]_*`]", " ", passage.title)
    title = " ".join(title.split())[:80] or "the website"
    if passage.kind == "answer":
        return "an answer from a coordinator"
    if passage.url:
        title = f"[{title}]({passage.url})"
    return f"{title}, page {passage.page}" if passage.page else title
