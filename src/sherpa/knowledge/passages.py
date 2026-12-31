"""Cut a document into passages small enough to search and to show a model."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 900

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Block:
    """One heading or paragraph."""

    text: str
    is_heading: bool = False


def split(blocks: list[Block], *, max_chars: int = MAX_CHARS) -> list[str]:
    """Pack paragraphs into passages. Each one starts with the heading it's under."""
    passages: list[str] = []
    heading = ""
    body: list[str] = []

    def close() -> None:
        if body:
            passages.append("\n".join([heading, *body] if heading else body))
            body.clear()

    for block in blocks:
        text = " ".join(block.text.split())
        if not text:
            continue
        if block.is_heading:
            close()
            heading = text
            continue
        for piece in _pieces(text, max_chars):
            if body and sum(len(b) + 1 for b in body) + len(piece) > max_chars:
                close()
            body.append(piece)
    close()
    return passages


def _pieces(text: str, max_chars: int) -> list[str]:
    """A paragraph as it is, or cut at sentence ends if it's too long."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > max_chars:  # no sentence ends: cut between words
            cut = sentence.rfind(" ", 1, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces
