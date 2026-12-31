"""An example of a plugin: volunteers offer a shift and take one that's offered.

It's a small MCP server that keeps its list in a file next to it. Copy it as a start for
one that talks to the calendar or the volunteer database you already have.
"""

import json
from datetime import date
from pathlib import Path

from mcp.server.mcpserver import MCPServer

LIST = Path(__file__).with_name("shift_swaps.json")
server = MCPServer("Shift swaps")


def _read() -> list[dict]:
    return json.loads(LIST.read_text()) if LIST.exists() else []


def _write(shifts: list[dict]) -> None:
    LIST.write_text(json.dumps(shifts, indent=2) + "\n")


@server.tool(title="See offered shifts")
def offered_shifts() -> str:
    """Shifts that somebody can't make and that are still free to take."""
    free = [s for s in _read() if not s["taken_by"]]
    return (
        "\n".join(f"Number {s['number']}: {s['day']}, {s['what']}" for s in free)
        or "No shifts are offered right now."
    )


@server.tool(title="Offer a shift")
def offer_shift(day: date, what: str) -> str:
    """Put a shift that somebody can't make on the list, for others to take."""
    shifts = _read()
    number = len(shifts) + 1
    shifts.append(
        {"number": number, "day": day.isoformat(), "what": what, "taken_by": ""}
    )
    _write(shifts)
    return f"It's on the list as number {number}."


@server.tool(title="Take a shift")
def take_shift(number: int, first_name: str) -> str:
    """Take a shift that's on the list."""
    shifts = _read()
    for shift in shifts:
        if shift["number"] == number and not shift["taken_by"]:
            shift["taken_by"] = first_name
            _write(shifts)
            return f"{first_name} now has the shift on {shift['day']}: {shift['what']}."
    raise ValueError("That shift isn't free any more.")


if __name__ == "__main__":
    server.run()
