"""Read an organization's website, following links on the same site.

Pages that robots.txt keeps out are left out. Addresses inside a private network
are refused, so a web address can't be used to look around the machine Sherpa
runs on.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup, Tag

from sherpa.knowledge.passages import Block, split
from sherpa.knowledge.pdf import MAX_BYTES, UnreadableError, read_pdf

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

USER_AGENT = "SherpaBot/1.0 (+https://github.com/theadityamittal/sherpa)"

_NOT_CONTENT = ("nav", "script", "style", "noscript", "template", "form", "svg")
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_BLOCKS = (*_HEADINGS, "p", "li", "td", "th", "dt", "dd", "blockquote", "address")
_SKIP_ENDINGS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".svg",
    ".mp4",
    ".mp3",
    ".zip",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".ics",
]


class WebsiteError(Exception):
    """The website can't be read, with words that say why."""


@dataclass(frozen=True)
class WebPage:
    url: str
    title: str
    passages: list[tuple[str, int | None]]


def read_website(
    start_url: str,
    *,
    max_pages: int = 60,
    pause: float = 0.2,
    client: httpx.Client | None = None,
    allow_private: bool = False,
    on_page: Callable[[int], None] | None = None,
) -> list[WebPage]:
    """Read up to ``max_pages`` pages, starting from one address.

    Raises:
        WebsiteError: If the first page can't be read.
    """
    if client is None:
        client = httpx.Client(
            timeout=15,
            follow_redirects=True,
            max_redirects=5,
            headers={"User-Agent": USER_AGENT},
        )
    if not allow_private:
        client.event_hooks["request"].append(_refuse_private_addresses)

    with client:
        queue = deque([start_url])
        seen: set[str] = set()
        pages: dict[str, WebPage] = {}
        site = ""
        robots = RobotFileParser()
        tried = 0
        problem = "it has no text I can read"

        while queue and len(pages) < max_pages and tried < max_pages * 3:
            url = queue.popleft()
            if _plain(url) in seen:
                continue
            seen.add(_plain(url))
            if site and not robots.can_fetch(USER_AGENT, url):
                continue
            tried += 1
            try:
                response = _fetch(client, url)
                final_url = str(response.url)
                if not site:  # where the first page ends up is the site
                    site = _host(final_url)
                    robots = _robots(client, final_url)
                    if not robots.can_fetch(USER_AGENT, final_url):
                        raise WebsiteError("its robots.txt asks not to be read")
                elif _host(final_url) != site:
                    continue
                seen.add(_plain(final_url))
                page, links = _parse(response, is_first=not pages)
            except WebsiteError:
                raise
            except (httpx.HTTPError, UnreadableError, ValueError) as e:
                logger.warning("Could not read %s: %s", url, e)
                if not site:
                    raise WebsiteError(_why(e)) from e
                if tried == 1:
                    problem = _why(e)
                continue
            if page.passages:
                pages.setdefault(_plain(final_url), page)
                if on_page:
                    on_page(len(pages))
            queue.extend(x for x in links if _host(x) == site and _plain(x) not in seen)
            time.sleep(pause)

    if not pages:
        raise WebsiteError(problem)
    return list(pages.values())


def _fetch(client: httpx.Client, url: str) -> httpx.Response:
    """Get a page, giving up if it's too large to be one."""
    with client.stream("GET", url) as response:
        response.raise_for_status()
        body = bytearray()
        for part in response.iter_bytes():
            body += part
            if len(body) > MAX_BYTES:
                raise ValueError("the page is larger than 20 MB")
        content = bytes(body)
    return httpx.Response(
        response.status_code,
        headers={"content-type": response.headers.get("content-type", "")},
        content=content,
        request=response.request,
    )


def _parse(response: httpx.Response, *, is_first: bool) -> tuple[WebPage, list[str]]:
    url = str(response.url)
    kind = response.headers.get("content-type", "").lower()
    if "pdf" in kind:
        name = unquote(urlparse(url).path.rsplit("/", 1)[-1]) or url
        return WebPage(url, name, read_pdf(response.content)), []
    if kind and "html" not in kind:
        raise ValueError(f"it's not a web page but {kind}")

    soup = BeautifulSoup(response.content, "lxml")
    links = [
        urldefrag(urljoin(url, str(a["href"]))).url
        for a in soup.find_all("a", href=True)
    ]
    links = [
        x
        for x in links
        if x.startswith(("http://", "https://"))
        and not urlparse(x).path.lower().endswith(tuple(_SKIP_ENDINGS))
    ]
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    # The header and footer repeat on every page. The first page keeps its footer,
    # because that's often the only place with an address or phone number.
    for tag in soup.find_all(_NOT_CONTENT):
        tag.decompose()
    if not is_first:
        for tag in soup.find_all(["header", "footer"]):
            if tag.find_parent(["article", "main"]) is None:
                tag.decompose()
    passages = split(_blocks(soup))
    return WebPage(url, title or url, [(p, None) for p in passages]), links


def _blocks(soup: BeautifulSoup) -> list[Block]:
    blocks: list[Block] = []
    for tag in soup.find_all([*_BLOCKS, "div", "section", "span"]):
        assert isinstance(tag, Tag)
        if tag.name in _BLOCKS:
            # A list item that holds paragraphs is read through those paragraphs
            if tag.find(_BLOCKS):
                continue
            text = tag.get_text(" ", strip=True)
        else:
            # Plenty of sites put text straight in a <div>. Take only its own words.
            if tag.find_parent(_BLOCKS):
                continue
            text = " ".join(
                s.strip() for s in tag.find_all(string=True, recursive=False)
            )
        if text.strip():
            blocks.append(Block(text, is_heading=tag.name in _HEADINGS))
    return blocks


def _robots(client: httpx.Client, url: str) -> RobotFileParser:
    robots = RobotFileParser()
    try:
        response = client.get(urljoin(url, "/robots.txt"))
        found = response.status_code == 200
        robots.parse(response.text.splitlines() if found else [])
    except httpx.HTTPError:
        robots.parse([])
    return robots


def _refuse_private_addresses(request: httpx.Request) -> None:
    """Runs before every request, redirects included."""
    host = request.url.host
    try:
        found: list[Any] = socket.getaddrinfo(host, None)
    except OSError as e:
        raise httpx.ConnectError(f"no such address: {host}") from e
    for entry in found:
        if not ipaddress.ip_address(entry[4][0].split("%")[0]).is_global:
            raise WebsiteError("that address is inside a private network")


def _why(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        return f"it answered with error {error.response.status_code}"
    if isinstance(error, httpx.TimeoutException):
        return "it took too long to answer"
    if isinstance(error, httpx.HTTPError):
        return "I couldn't reach it"
    return str(error)


def _host(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _plain(url: str) -> str:
    """One spelling for each page, so none is read twice."""
    parts = urlparse(url)
    query = f"?{parts.query}" if parts.query else ""
    return f"{_host(url)}{parts.path.rstrip('/') or '/'}{query}"
