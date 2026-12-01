import pytest
from langchain_core.messages import SystemMessage

from agent_ia_langgraph.agent import Agent, HistorySummarized, SummaryFailed
from tests.fakes import RecordingChatModel


def test_old_turns_are_replaced_by_a_summary_sent_in_the_system_prompt() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                "Hello Paul.",  # turn 1
                "Paul introduced himself.",  # the summary, at the start of turn 2
                "Nice city.",  # turn 2
            ]
        )
    )
    agent = Agent(
        model,
        system_prompt="Be brief.",
        max_history_tokens=1,
        keep_recent_turns=1,
    )
    agent.chat("Hi, I am Paul.")

    agent.chat("I live in Douala.")

    # The summary request carries the old turn.
    summary_request = model.received[1]
    assert "Hi, I am Paul." in summary_request[-1].text
    # The answer gets the summary in its system prompt, then the kept turn.
    system, *messages = model.received[2]
    assert isinstance(system, SystemMessage)
    assert "Be brief." in system.text
    assert "Paul introduced himself." in system.text
    assert [(message.type, message.text) for message in messages] == [
        ("human", "I live in Douala."),
    ]
    # The old turn is gone from the conversation.
    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "I live in Douala."),
        ("ai", "Nice city."),
    ]


def test_below_the_threshold_the_conversation_is_kept_whole() -> None:
    model = RecordingChatModel(messages=iter(["Hello Paul.", "Nice city."]))
    agent = Agent(model, max_history_tokens=1000, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")

    agent.chat("I live in Douala.")

    assert len(model.received) == 2  # no summary request
    assert [message.text for message in agent.history] == [
        "Hi, I am Paul.",
        "Hello Paul.",
        "I live in Douala.",
        "Nice city.",
    ]


def test_a_new_summary_takes_in_the_previous_one() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                "Hello Paul.",
                "Paul introduced himself.",  # summary 1, at the start of turn 2
                "Nice city.",
                "Paul lives in Douala.",  # summary 2, at the start of turn 3
                "Noted.",
            ]
        )
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")
    agent.chat("I live in Douala.")

    agent.chat("I like football.")

    second_request = model.received[3][-1].text
    assert "Paul introduced himself." in second_request
    assert "I live in Douala." in second_request
    system = model.received[4][0]
    assert isinstance(system, SystemMessage)
    assert "Paul lives in Douala." in system.text
    assert "Paul introduced himself." not in system.text


def test_a_cancelled_turn_brings_back_the_turns_its_summary_removed() -> None:
    model = RecordingChatModel(
        messages=iter(["Hello Paul.", "Paul introduced himself."]),
        failure=RuntimeError("API unavailable"),
        fail_from_call=3,
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")

    # The summary removes turn 1, then the answer fails.
    with pytest.raises(RuntimeError, match="API unavailable"):
        agent.chat("I live in Douala.")

    assert [message.text for message in agent.history] == [
        "Hi, I am Paul.",
        "Hello Paul.",
    ]


def test_a_failed_summary_keeps_the_conversation_and_the_turn_goes_on() -> None:
    model = RecordingChatModel(
        messages=iter(["Hello Paul.", "Nice city."]),
        failure=RuntimeError("Summary unavailable"),
        fail_from_call=2,  # the summary request, at the start of turn 2
        fail_until_call=2,
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")

    reply = agent.chat("I live in Douala.")

    assert reply == "Nice city."
    assert [message.text for message in agent.history] == [
        "Hi, I am Paul.",
        "Hello Paul.",
        "I live in Douala.",
        "Nice city.",
    ]


def test_ctrl_c_during_the_summary_cancels_the_turn() -> None:
    model = RecordingChatModel(
        messages=iter(["Hello Paul.", "Nice city."]),
        failure=KeyboardInterrupt(),
        fail_from_call=2,  # the summary request only
        fail_until_call=2,
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")

    # The user wants to stop: it is not a failed summary to work around.
    with pytest.raises(KeyboardInterrupt):
        agent.chat("I live in Douala.")

    assert [message.text for message in agent.history] == [
        "Hi, I am Paul.",
        "Hello Paul.",
    ]


def test_the_stream_reports_a_summary() -> None:
    model = RecordingChatModel(
        messages=iter(["Hello Paul.", "Paul introduced himself.", "Nice city."])
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")

    events = list(agent.chat_stream("I live in Douala."))

    assert HistorySummarized(summarized=2, kept=1) in events


def test_the_stream_reports_a_failed_summary() -> None:
    model = RecordingChatModel(
        messages=iter(["Hello Paul.", "Nice city."]),
        failure=RuntimeError("Summary unavailable"),
        fail_from_call=2,
        fail_until_call=2,
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")

    events = list(agent.chat_stream("I live in Douala."))

    assert SummaryFailed(error="Summary unavailable") in events


def test_the_summary_can_be_read_with_the_history() -> None:
    model = RecordingChatModel(
        messages=iter(["Hello Paul.", "Paul introduced himself.", "Nice city."])
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("Hi, I am Paul.")
    assert agent.summary == ""

    agent.chat("I live in Douala.")

    assert agent.summary == "Paul introduced himself."


@pytest.mark.parametrize(
    ("max_history_tokens", "keep_recent_turns", "message"),
    [
        (0, 2, "max_history_tokens must be at least 1"),
        (1000, 0, "keep_recent_turns must be at least 1"),
    ],
)
def test_the_summary_settings_must_make_sense(
    max_history_tokens: int, keep_recent_turns: int, message: str
) -> None:
    model = RecordingChatModel(messages=iter([]))

    with pytest.raises(ValueError, match=message):
        Agent(
            model,
            max_history_tokens=max_history_tokens,
            keep_recent_turns=keep_recent_turns,
        )
