import pytest
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool, tool

from agent_ia_langgraph.agent import Agent, ApprovalRequest
from tests.fakes import RecordingChatModel


class NoteRecorder:
    """A sensitive tool for the tests: it records the notes it saves."""

    def __init__(self) -> None:
        self.saved: list[str] = []

    def save_note(self, title: str) -> str:
        """Save a note."""
        self.saved.append(title)
        return f"Saved {title}"

    def as_tool(self) -> BaseTool:
        return tool(self.save_note)


def ask_to_save(title: str, call_id: str) -> AIMessage:
    """A model reply that asks for save_note, as Gemini would."""
    call = ToolCall(name="save_note", args={"title": title}, id=call_id)
    return AIMessage(content="", tool_calls=[call])


def test_a_call_to_a_tool_to_confirm_pauses_the_turn_before_it_runs() -> None:
    notes = NoteRecorder()
    model = RecordingChatModel(messages=iter([ask_to_save("Meeting", "call_1")]))
    agent = Agent(model, tools=[notes.as_tool()], confirm_tools={"save_note"})

    result = agent.chat("Save a note about the meeting.")

    call = ToolCall(
        name="save_note", args={"title": "Meeting"}, id="call_1", type="tool_call"
    )
    assert result == ApprovalRequest(calls=[call])
    assert notes.saved == []


def test_an_approved_call_runs_once_and_the_turn_goes_on() -> None:
    notes = NoteRecorder()
    model = RecordingChatModel(
        messages=iter([ask_to_save("Meeting", "call_1"), "The note is saved."])
    )
    agent = Agent(model, tools=[notes.as_tool()], confirm_tools={"save_note"})
    agent.chat("Save a note about the meeting.")

    reply = agent.resume({"call_1"})

    assert reply == "The note is saved."
    assert notes.saved == ["Meeting"]


def test_calls_in_one_reply_are_reviewed_together_and_each_runs_at_most_once() -> None:
    notes = NoteRecorder()
    both = AIMessage(
        content="",
        tool_calls=[
            ToolCall(name="save_note", args={"title": "Meeting"}, id="call_1"),
            ToolCall(name="save_note", args={"title": "Secret"}, id="call_2"),
        ],
    )
    model = RecordingChatModel(messages=iter([both, "One note is saved."]))
    agent = Agent(model, tools=[notes.as_tool()], confirm_tools={"save_note"})

    request = agent.chat("Save two notes.")
    assert isinstance(request, ApprovalRequest)
    assert [call["id"] for call in request.calls] == ["call_1", "call_2"]

    reply = agent.resume({"call_1"})

    # LangGraph runs a resumed node again from its start: the approved call
    # must still run once, and the declined one never.
    assert reply == "One note is saved."
    assert notes.saved == ["Meeting"]


def test_only_the_calls_to_tools_to_confirm_are_reviewed() -> None:
    notes = NoteRecorder()

    @tool
    def get_time() -> str:
        """Get the current time."""
        return "10:00"

    mixed = AIMessage(
        content="",
        tool_calls=[
            ToolCall(name="get_time", args={}, id="call_1"),
            ToolCall(name="save_note", args={"title": "Meeting"}, id="call_2"),
        ],
    )
    model = RecordingChatModel(messages=iter([mixed]))
    agent = Agent(model, tools=[get_time, notes.as_tool()], confirm_tools={"save_note"})

    request = agent.chat("Save the time in a note.")

    assert isinstance(request, ApprovalRequest)
    assert [call["name"] for call in request.calls] == ["save_note"]


def test_a_declined_call_does_not_run_and_the_model_is_told() -> None:
    notes = NoteRecorder()
    model = RecordingChatModel(
        messages=iter([ask_to_save("Meeting", "call_1"), "I did not save it."])
    )
    agent = Agent(model, tools=[notes.as_tool()], confirm_tools={"save_note"})
    agent.chat("Save a note about the meeting.")

    reply = agent.resume(set())

    assert reply == "I did not save it."
    assert notes.saved == []
    refusal = model.received[1][-1]
    assert isinstance(refusal, ToolMessage)
    assert refusal.status == "error"
    assert "declined" in refusal.text


def test_cancel_drops_the_paused_turn_and_the_next_turn_starts_afresh() -> None:
    notes = NoteRecorder()
    model = RecordingChatModel(
        messages=iter(["Hello.", ask_to_save("Meeting", "call_1"), "Hi again."])
    )
    agent = Agent(model, tools=[notes.as_tool()], confirm_tools={"save_note"})
    agent.chat("Hi.")
    agent.chat("Save a note about the meeting.")

    agent.cancel()

    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "Hi."),
        ("ai", "Hello."),
    ]
    # The paused question is gone: a new message starts a new turn.
    assert agent.chat("Are you there?") == "Hi again."
    assert notes.saved == []


def test_cancel_without_a_paused_turn_changes_nothing() -> None:
    model = RecordingChatModel(messages=iter(["Hello."]))
    agent = Agent(model)
    agent.chat("Hi.")

    agent.cancel()

    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "Hi."),
        ("ai", "Hello."),
    ]


def test_a_turn_failing_after_its_approval_leaves_none_of_its_messages() -> None:
    notes = NoteRecorder()
    model = RecordingChatModel(
        messages=iter(["Hello.", ask_to_save("Meeting", "call_1")]),
        failure=RuntimeError("API unavailable"),
        fail_from_call=3,
    )
    agent = Agent(model, tools=[notes.as_tool()], confirm_tools={"save_note"})
    agent.chat("Hi.")
    agent.chat("Save a note about the meeting.")

    # The note is saved, then the model call that follows fails.
    with pytest.raises(RuntimeError, match="API unavailable"):
        agent.resume({"call_1"})

    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "Hi."),
        ("ai", "Hello."),
    ]
