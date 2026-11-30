from pathlib import Path

import pytest
from langchain_core.tools import BaseTool

from agent_ia_langgraph.tools import TOOLS_TO_CONFIRM, build_tools


@pytest.fixture
def notes_dir(tmp_path: Path) -> Path:
    """A notes folder that does not exist yet."""
    return tmp_path / "notes"


@pytest.fixture
def write_note(notes_dir: Path) -> BaseTool:
    """The write_note tool the agent gets, saving notes in notes_dir."""
    tools = {tool.name: tool for tool in build_tools(notes_dir)}
    return tools["write_note"]


def test_write_note_needs_the_users_approval(notes_dir: Path) -> None:
    tool_names = {tool.name for tool in build_tools(notes_dir)}

    assert "write_note" in TOOLS_TO_CONFIRM
    # A misspelled name would silently confirm nothing.
    assert TOOLS_TO_CONFIRM.issubset(tool_names)


def test_write_note_creates_the_notes_folder_and_the_note(
    write_note: BaseTool, notes_dir: Path
) -> None:
    assert not notes_dir.exists()

    path = write_note.invoke({"title": "Meeting", "content": "Thursday at 10"})

    assert Path(path) == notes_dir / "Meeting.md"
    assert (notes_dir / "Meeting.md").read_text(encoding="utf-8") == "Thursday at 10"


@pytest.mark.parametrize(
    "title",
    [
        "Meeting",
        "todo_2026-11",
        "Réunion à 10h",  # \w accepts accented letters
        "a" * 50,
    ],
)
def test_write_note_accepts_valid_titles(
    write_note: BaseTool, notes_dir: Path, title: str
) -> None:
    write_note.invoke({"title": title, "content": "ok"})

    assert (notes_dir / f"{title}.md").read_text(encoding="utf-8") == "ok"


@pytest.mark.parametrize(
    "title",
    [
        # Paths that would leave the notes folder
        "../outside",
        "../../.bashrc",
        "/etc/passwd",
        "sub/folder",
        "back\\slash",
        # Not a plain file name
        "with.dot",
        "line\nbreak",
        "",
        "a" * 51,
    ],
)
def test_write_note_rejects_invalid_titles(
    write_note: BaseTool, notes_dir: Path, title: str
) -> None:
    with pytest.raises(ValueError, match="Invalid title"):
        write_note.invoke({"title": title, "content": "x"})

    # Nothing is written, not even the folder.
    assert not notes_dir.exists()


def test_write_note_accepts_the_longest_allowed_content(
    write_note: BaseTool, notes_dir: Path
) -> None:
    write_note.invoke({"title": "Long", "content": "x" * 10_000})

    assert (notes_dir / "Long.md").stat().st_size == 10_000


def test_write_note_rejects_a_too_long_content(
    write_note: BaseTool, notes_dir: Path
) -> None:
    with pytest.raises(ValueError, match="too long"):
        write_note.invoke({"title": "Long", "content": "x" * 10_001})

    assert not notes_dir.exists()


def test_write_note_never_overwrites_an_existing_note(
    write_note: BaseTool, notes_dir: Path
) -> None:
    write_note.invoke({"title": "Meeting", "content": "first"})

    with pytest.raises(ValueError, match="'Meeting' already exists"):
        write_note.invoke({"title": "Meeting", "content": "second"})

    assert (notes_dir / "Meeting.md").read_text(encoding="utf-8") == "first"
