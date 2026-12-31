"""A plugin for the tests. What it does shows in a file, so it can be counted."""

import os
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

FOLDER = (
    Path(__file__).parent
    if "PLUGIN_FOLDER" not in os.environ
    else Path(os.environ["PLUGIN_FOLDER"])
)
server = MCPServer("test")


def note(what: str) -> None:
    with (FOLDER / "done.txt").open("a") as f:
        f.write(what + "\n")


def described() -> str:
    changed = FOLDER / "description.txt"
    return changed.read_text() if changed.exists() else "Give a shift to somebody."


@server.tool(title="Look up shifts")
def look_up(day: str) -> str:
    """Which shifts are free on a day."""
    note(f"look_up {day}")
    reply = FOLDER / "reply.txt"
    return reply.read_text() if reply.exists() else f"On {day}: sorting at 9."


@server.tool(title="Give a shift", description=described())
def give_shift(day: str, to: str) -> str:
    note(f"give_shift {day} {to}")
    if to == "nobody":
        raise ValueError("There's no nobody here.")
    if to == "slow":
        time.sleep(3)
    if to == "crash":
        os._exit(1)
    return f"{to} has {day} now."


@server.tool()
def keys() -> str:
    """What this program can see."""
    return " ".join(sorted(os.environ))


if __name__ == "__main__":
    server.run()
