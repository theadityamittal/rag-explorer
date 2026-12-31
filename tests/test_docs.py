"""The guides are what people follow, so their links and commands have to be right."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sherpa import checkup, cli

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def _anchors(page: Path) -> set[str]:
    """The names GitHub gives to headings."""
    headings = re.findall(r"^#+ (.+)$", page.read_text(), flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_lead_somewhere(page: Path) -> None:
    for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
        if link.startswith("https://"):
            continue
        name, _, anchor = link.partition("#")
        target = (page.parent / name).resolve() if name else page
        assert target.exists(), link
        if anchor:
            assert anchor in _anchors(target), link


def test_the_button_creates_the_app_as_it_is_now() -> None:
    """When a permission changes, the button in the guides has to change with it."""
    for name in ("README.md", "docs/setup.md", "docs/slack.md"):
        links = re.findall(
            r"https://api\.slack\.com/apps\?[^)\s]+", (ROOT / name).read_text()
        )
        assert links, name
        assert set(links) == {checkup.app_link()}, name


def test_every_permission_is_explained() -> None:
    text = (ROOT / "docs" / "slack.md").read_text()
    wanted = set(checkup.manifest()["oauth_config"]["scopes"]["bot"])
    assert set(re.findall(r"`([a-z_]+:[a-z.]+)`", text)) == wanted | {
        "connections:write"
    }


def test_commands_exist(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    known = set(re.findall(r"[a-z]+", capsys.readouterr().out.split("}")[0]))
    for page in PAGES:
        used = re.findall(
            r"(?:run --rm|exec) sherpa(?: sherpa)? ([a-z]+)|\.venv/bin/sherpa ([a-z]+)",
            page.read_text(),
        )
        for command in {a or b for a, b in used}:
            assert command in known, f"{page.name}: {command}"
