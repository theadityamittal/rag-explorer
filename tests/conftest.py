from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.simulator.world import World

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything the tests talk to is on this computer."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    """A workspace that isn't set up yet."""
    with World(tmp_path) as w:
        yield w
        w.settle()
        w.check()


@pytest.fixture
def shelf(world: World) -> World:
    """A workspace that's set up and has read its website."""
    world.set_up()
    return world
