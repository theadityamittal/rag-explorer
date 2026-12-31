"""``plugins.toml``: which servers there are and how to reach them."""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from dotenv import dotenv_values

if TYPE_CHECKING:
    from pathlib import Path

_NAME = re.compile(r"[a-z](?:[a-z0-9_]{0,19}[a-z0-9])?")
_KNOWN = {"command", "args", "env", "url", "headers"}


class PluginError(Exception):
    """Something about a plugin doesn't work, with words for people."""


@dataclass(frozen=True)
class Server:
    name: str
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict, repr=False)
    folder: str = ""  # where the command runs
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def goes_to(self) -> str:
        """Who gets what's sent to it, as far as can be seen from here."""
        if self.url:
            return urlparse(self.url).hostname or self.url
        return "a program on this computer, which may pass it on"

    @property
    def identity(self) -> str:
        """What's run or called. Another program under the same name isn't the same."""
        return json.dumps([self.command, *self.args, self.url])


def read_servers(path: Path, *, env_file: Path | None = None) -> list[Server]:
    """The servers in the file, with ``$NAME`` filled in from the environment or .env."""
    if not path.exists():
        return []
    try:
        found = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise PluginError(f"{path.name} can't be read: {e}") from e
    secrets = {
        **(dotenv_values(env_file) if env_file and env_file.exists() else {}),
        **os.environ,
    }
    return [
        replace(_server(name, values, secrets), folder=str(path.parent.resolve()))
        for name, values in found.get("servers", {}).items()
    ]


def _server(name: str, values: Any, secrets: dict[str, str | None]) -> Server:
    where = f"plugins.toml, server {name}"
    if not _NAME.fullmatch(name) or "__" in name:
        raise PluginError(
            f"{where}: a name has small letters, digits and single underscores inside, at most 21"
        )
    if not isinstance(values, dict) or set(values) - _KNOWN:
        raise PluginError(f"{where}: only {', '.join(sorted(_KNOWN))} can be set")
    if bool(values.get("command")) == bool(values.get("url")):
        raise PluginError(f"{where}: it needs either a command or a url")
    url = str(values.get("url", ""))
    if url and urlparse(url).scheme != "https" and not _is_here(url):
        raise PluginError(f"{where}: an address elsewhere has to start with https://")

    def filled(texts: Any) -> dict[str, str]:
        ready = {}
        for key, value in dict(texts or {}).items():
            missing = [
                n for n in re.findall(r"\$(\w+)", str(value)) if not secrets.get(n)
            ]
            if missing:
                raise PluginError(f"{where}: {missing[0]} isn't set in .env")
            ready[str(key)] = re.sub(
                r"\$(\w+)", lambda m: str(secrets[str(m[1])]), str(value)
            )
        return ready

    command = str(values.get("command", ""))
    return Server(
        name=name,
        # The Python that runs Sherpa has what an example needs, another may not
        command=sys.executable if command == "python" else command,
        args=tuple(str(a) for a in values.get("args", [])),
        env=filled(values.get("env")),
        url=url,
        headers=filled(values.get("headers")),
    )


def _is_here(url: str) -> bool:
    return urlparse(url).hostname in ("localhost", "127.0.0.1", "host.docker.internal")
