from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent_ia_langgraph.tools import build_tools


# Building the tools writes nothing: the folder is only created with a note.
@pytest.mark.parametrize("tool", build_tools(Path("notes")), ids=lambda tool: tool.name)
def test_every_parameter_of_every_tool_is_described_to_the_model(
    tool: BaseTool,
) -> None:
    # The model only sees this schema: an undescribed parameter leaves it guessing.
    parameters = convert_to_openai_tool(tool)["function"]["parameters"]

    for name, schema in parameters["properties"].items():
        assert schema.get("description"), f"{tool.name}: {name} has no description"


def tool_named(name: str, tools: tuple[BaseTool, ...]) -> BaseTool:
    """The tool of that name among the agent's tools."""
    return next(tool for tool in tools if tool.name == name)


def test_get_current_time_gives_the_time_in_the_requested_timezone() -> None:
    get_current_time = tool_named("get_current_time", build_tools(Path("notes")))

    result = datetime.fromisoformat(get_current_time.invoke({"timezone": "Asia/Tokyo"}))

    # Tokyo has no daylight saving time, so its offset is always UTC+9.
    assert result.utcoffset() == timedelta(hours=9)
    # By default, the chat reads the real clock.
    assert abs(result - datetime.now(UTC)) < timedelta(minutes=1)


def test_get_current_time_can_read_a_fixed_clock() -> None:
    # An evaluation fixes the time, so that the expected answers are known.
    def now() -> datetime:
        return datetime(2026, 12, 2, 14, 10, tzinfo=UTC)

    get_current_time = tool_named("get_current_time", build_tools(Path("notes"), now))

    result = get_current_time.invoke({"timezone": "Asia/Tokyo"})

    assert result == "2026-12-02T23:10:00+09:00"
