from langchain_core.messages import SystemMessage

from agent_ia_langgraph.agent import Agent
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
