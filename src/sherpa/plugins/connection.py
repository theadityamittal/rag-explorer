"""One server, kept open on a thread of its own.

The protocol's library is asynchronous and the rest of Sherpa isn't, so everything
asynchronous stays in this file.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from concurrent.futures import TimeoutError as TookTooLongError
from typing import TYPE_CHECKING, Any

from sherpa.plugins.config import PluginError

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from sherpa.plugins.config import Server

logger = logging.getLogger(__name__)

TO_CONNECT = 30.0
TO_ANSWER = 20.0


class Connection:
    """Raises PluginError and nothing else, whatever the server does."""

    def __init__(self, server: Server) -> None:
        self.server = server
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Any = None
        self._closing: asyncio.Event | None = None
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        return self._client is not None

    def open(self) -> None:
        with self._lock:
            if self.is_open:
                return
            try:
                import mcp  # noqa: F401
            except ImportError as e:
                raise PluginError(
                    "Plugins need one more package: uv pip install '.[mcp]'"
                ) from e
            opened = threading.Event()
            problem: list[BaseException] = []
            threading.Thread(
                target=self._live,
                args=(opened, problem),
                name=f"plugin-{self.server.name}",
                daemon=True,
            ).start()
            if not opened.wait(TO_CONNECT):
                self.close()
                raise PluginError(f"{self.server.name} took too long to start")
            if problem:
                raise PluginError(
                    f"{self.server.name} can't be reached: {_first(problem[0])}"
                )

    def _live(self, opened: threading.Event, problem: list[BaseException]) -> None:
        async def stay() -> None:
            self._loop, self._closing = asyncio.get_running_loop(), asyncio.Event()
            async with self._connect() as client:
                self._client = client
                opened.set()
                await self._closing.wait()

        try:
            asyncio.run(stay())
        except BaseException as e:
            problem.append(e)
            if opened.is_set():
                logger.warning("%s closed: %s", self.server.name, _first(e))
        finally:
            self._client = None
            opened.set()

    def _connect(self) -> Any:
        import httpx2
        from mcp import Client, StdioServerParameters
        from mcp.client.streamable_http import streamable_http_client

        options: dict[str, Any] = {
            "read_timeout_seconds": TO_ANSWER,
            "cache": None,  # a changed tool has to show at once
            "validate_tool_results": False,
        }
        if self.server.url:
            # No redirects, or what people wrote could end up at another address
            http = httpx2.AsyncClient(
                headers=self.server.headers, timeout=TO_ANSWER, follow_redirects=False
            )
            return Client(
                streamable_http_client(self.server.url, http_client=http), **options
            )
        # It gets PATH, HOME and the like, and what plugins.toml names. Not our keys
        return Client(
            StdioServerParameters(
                command=self.server.command,
                args=list(self.server.args),
                env=self.server.env,
                cwd=self.server.folder or None,
            ),
            **options,
        )

    def close(self) -> None:
        if self._loop and self._closing and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._closing.set)

    def tools(self) -> list[dict[str, Any]]:
        async def every_page() -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            cursor = None
            for _ in range(20):
                page = await self._client.list_tools(cursor=cursor)
                found += [
                    {
                        "name": t.name,
                        "title": t.title or "",
                        "description": t.description or "",
                        "schema": t.input_schema,
                    }
                    for t in page.tools
                ]
                cursor = page.next_cursor
                if not cursor:
                    break
            return found

        found: list[dict[str, Any]] = self._wait_for(every_page())
        return found

    def call(self, tool: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        """(whether it worked, what it said). An error means nobody knows."""
        result = self._wait_for(self._client_call(tool, arguments))
        parts = [
            c.text
            for c in result.content
            if getattr(c, "type", "") == "text" and c.text
        ]
        if not parts and result.structured_content:
            parts = [json.dumps(result.structured_content, ensure_ascii=False)]
        return not result.is_error, "\n".join(parts)

    async def _client_call(self, tool: str, arguments: dict[str, Any]) -> Any:
        return await self._client.call_tool(tool, arguments)

    def _wait_for(self, work: Coroutine[Any, Any, Any]) -> Any:
        if not self._client or not self._loop:
            work.close()
            raise PluginError(f"{self.server.name} isn't connected")
        future = asyncio.run_coroutine_threadsafe(work, self._loop)
        try:
            return future.result(TO_ANSWER + 2)
        except TookTooLongError as e:
            future.cancel()
            raise PluginError(f"{self.server.name} took too long") from e
        except BaseException as e:
            raise PluginError(f"{self.server.name} failed: {_first(e)}") from e


def _first(error: BaseException) -> str:
    """The error behind a group of them."""
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    # An address can have a key in it
    words = re.sub(r"\w+://\S+", "its address", str(error))
    return f"{type(error).__name__}: {words}"[:200]
