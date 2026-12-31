"""Change settings in a .env file and leave the rest of it as it was."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def change(path: Path, values: dict[str, str]) -> None:
    """Write the values where they stand, or at the end. Notes and order are kept.

    A new file starts as a copy of the example, if that's there. An empty value means
    "the default". The file holds
    keys, so only its owner may read it, and it's swapped in whole.
    """
    example = path.with_name(".env.example")
    start = path if path.exists() else example
    lines = start.read_text().splitlines() if start.exists() else []
    left = dict(values)
    kept = []
    for line in lines:
        name = _name(line)
        if name not in values:
            kept.append(line)
        elif name in left:  # a second one further down would win, so it goes
            kept.append(f"{name}={_quoted(left.pop(name))}")
    kept += [f"{name}={_quoted(value)}" for name, value in left.items() if value]

    new = path.with_name(f"{path.name}.new")
    with os.fdopen(
        os.open(new, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w"
    ) as f:
        f.write("\n".join(kept) + "\n")
    if hasattr(os, "chown") and os.geteuid() == 0:
        # In a container it's written by root, and should be yours all the same
        folder = path.parent.stat()
        os.chown(new, folder.st_uid, folder.st_gid)
    new.replace(path)


def _name(line: str) -> str:
    found = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
    return found[1].upper() if found else ""


def _quoted(value: str) -> str:
    """Single quotes keep a $ or # in a password from meaning something."""
    if re.fullmatch(r"[A-Za-z0-9_\-.:/@%+,=~?&]*", value):
        return value
    if not can_hold(value):
        raise ValueError("a value with these quotes or a line break can't be saved")
    return f'"{value}"' if "'" in value else f"'{value}'"


def can_hold(value: str) -> bool:
    if "\n" in value or "\r" in value:
        return False
    return "'" not in value or not re.search(r'["$\\`]', value)
