from langchain_core.messages import AIMessage, ToolCall, UsageMetadata
from langchain_core.tools import tool

from agent_ia_langgraph.agent import (
    Agent,
    ModelCalled,
    Reply,
    TextChunk,
    ToolDone,
    ToolRequested,
)
from tests.fakes import RecordingChatModel


@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    if city == "Atlantis":
        raise ValueError(f"Unknown city: {city}")
    return f"Sunny in {city}"


def ask_for_weather(city: str, call_id: str) -> AIMessage:
    """A model reply that asks for get_weather, as Gemini would."""
    call = ToolCall(name="get_weather", args={"city": city}, id=call_id)
    return AIMessage(content="", tool_calls=[call])


def test_chat_stream_yields_the_reply_piece_by_piece_then_the_whole_reply() -> None:
    # The fake model streams its reply word by word, as Gemini streams tokens.
    model = RecordingChatModel(messages=iter(["Hello there, friend."]))
    agent = Agent(model)

    events = list(agent.chat_stream("Hi."))

    chunks = [event.text for event in events if isinstance(event, TextChunk)]
    assert len(chunks) > 1
    assert "".join(chunks) == "Hello there, friend."
    assert events[-1] == Reply(text="Hello there, friend.")


def test_a_stream_left_before_the_end_of_the_turn_cancels_the_turn() -> None:
    model = RecordingChatModel(messages=iter(["Hello.", "Hello there, friend."]))
    agent = Agent(model)
    agent.chat("Hi.")

    stream = agent.chat_stream("How are you?")
    next(stream)
    # What the chat does on Ctrl+C while it prints a piece of the reply.
    stream.close()

    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "Hi."),
        ("ai", "Hello."),
    ]


def test_a_stream_left_once_the_reply_is_given_keeps_the_turn() -> None:
    model = RecordingChatModel(messages=iter(["Hello there, friend."]))
    agent = Agent(model)

    stream = agent.chat_stream("Hi.")
    for event in stream:
        if isinstance(event, Reply):
            break
    stream.close()

    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "Hi."),
        ("ai", "Hello there, friend."),
    ]


def test_the_stream_shows_each_tool_call_and_its_result() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                ask_for_weather("Douala", "call_1"),
                ask_for_weather("Atlantis", "call_2"),
                "Sunny in Douala, and Atlantis is unknown.",
            ]
        )
    )
    agent = Agent(model, tools=[get_weather])

    events = list(agent.chat_stream("What is the weather in Douala and Atlantis?"))

    trace = [e for e in events if isinstance(e, ToolRequested | ToolDone)]
    assert trace[:3] == [
        ToolRequested(name="get_weather", args={"city": "Douala"}),
        ToolDone(name="get_weather", result="Sunny in Douala", failed=False),
        ToolRequested(name="get_weather", args={"city": "Atlantis"}),
    ]
    error = trace[3]
    assert isinstance(error, ToolDone)
    assert error.failed
    assert "Unknown city: Atlantis" in error.result
    assert len(trace) == 4


def usage(input_tokens: int, output_tokens: int) -> UsageMetadata:
    """The token counts of a model call, as Gemini reports them."""
    return UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )


def test_the_stream_reports_each_model_call_with_its_tokens() -> None:
    call = ToolCall(name="get_weather", args={"city": "Douala"}, id="call_1")
    model = RecordingChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[call], usage_metadata=usage(10, 5)),
                AIMessage(content="Sunny in Douala.", usage_metadata=usage(30, 4)),
            ]
        )
    )
    agent = Agent(model, tools=[get_weather])

    events = list(agent.chat_stream("What is the weather in Douala?"))

    assert [e for e in events if isinstance(e, ModelCalled)] == [
        ModelCalled(number=1, input_tokens=10, output_tokens=5),
        ModelCalled(number=2, input_tokens=30, output_tokens=4),
    ]


def test_the_text_of_the_stream_is_only_the_models() -> None:
    model = RecordingChatModel(
        messages=iter([ask_for_weather("Douala", "call_1"), "It is sunny."])
    )
    agent = Agent(model, tools=[get_weather])

    events = list(agent.chat_stream("What is the weather in Douala?"))

    # The tool's result is a message of the graph too, but not the model's text.
    text = "".join(event.text for event in events if isinstance(event, TextChunk))
    assert text == "It is sunny."
