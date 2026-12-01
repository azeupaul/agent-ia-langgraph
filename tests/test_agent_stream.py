from agent_ia_langgraph.agent import Agent, Reply, TextChunk
from tests.fakes import RecordingChatModel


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
