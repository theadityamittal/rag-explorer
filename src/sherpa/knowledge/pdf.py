"""Read a PDF handbook."""

from __future__ import annotations

import io
import logging

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from sherpa.knowledge.passages import Block, split

logger = logging.getLogger(__name__)

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 300


class UnreadableError(Exception):
    """The file can't be used, with words that say why."""


def read_pdf(data: bytes) -> list[tuple[str, int | None]]:
    """The text as (passage, page number)."""
    if len(data) > MAX_BYTES:
        raise UnreadableError("it's larger than 20 MB")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableError("it's locked with a password")
        passages: list[tuple[str, int | None]] = []
        for number, page in enumerate(reader.pages[:MAX_PAGES], start=1):
            paragraphs = (page.extract_text() or "").split("\n\n")
            passages += [(p, number) for p in split([Block(t) for t in paragraphs])]
    except UnreadableError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, RecursionError) as e:
        logger.warning("Could not read a PDF: %s", e)
        raise UnreadableError("it doesn't open as a PDF") from e
    if not passages:
        raise UnreadableError("it has no text in it, so it's probably a scan")
    return passages
