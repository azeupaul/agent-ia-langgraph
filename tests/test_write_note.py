from pathlib import Path

import pytest
from langchain_core.tools import BaseTool

from agent_ia_langgraph.tools import build_tools


@pytest.fixture
def notes_dir(tmp_path: Path) -> Path:
    """A notes folder that does not exist yet."""
    return tmp_path / "notes"


@pytest.fixture
def write_note(notes_dir: Path) -> BaseTool:
    """The write_note tool the agent gets, saving notes in notes_dir."""
    tools = {tool.name: tool for tool in build_tools(notes_dir)}
    return tools["write_note"]


def test_write_note_creates_the_notes_folder_and_the_note(
    write_note: BaseTool, notes_dir: Path
) -> None:
    assert not notes_dir.exists()

    path = write_note.invoke({"title": "Meeting", "content": "Thursday at 10"})

    assert Path(path) == notes_dir / "Meeting.md"
    assert (notes_dir / "Meeting.md").read_text(encoding="utf-8") == "Thursday at 10"


def test_write_note_never_overwrites_an_existing_note(
    write_note: BaseTool, notes_dir: Path
) -> None:
    write_note.invoke({"title": "Meeting", "content": "first"})

    with pytest.raises(ValueError, match="'Meeting' already exists"):
        write_note.invoke({"title": "Meeting", "content": "second"})

    assert (notes_dir / "Meeting.md").read_text(encoding="utf-8") == "first"
