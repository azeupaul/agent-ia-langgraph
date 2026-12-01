import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent_ia_langgraph.agent import Agent, ExtractionError
from tests.fakes import RecordingChatModel


class City(BaseModel):
    """A schema for the tests: the city the user lives in."""

    name: str = Field(min_length=1)


def test_extract_returns_what_the_conversation_says_as_a_pydantic_object() -> None:
    model = RecordingChatModel(messages=iter(["Nice city.", '{"name": "Douala"}']))
    agent = Agent(model, system_prompt="Be brief.")
    agent.chat("I live in Douala.")

    city = agent.extract("Which city does the user live in?", City)

    assert city == City(name="Douala")
    # The request is the conversation, then the instruction, without the
    # chat's system prompt: the question is about the conversation.
    system, *messages = model.received[1]
    assert isinstance(system, SystemMessage)
    assert "Be brief." not in system.text
    assert [(message.type, message.text) for message in messages] == [
        ("human", "I live in Douala."),
        ("ai", "Nice city."),
        ("human", "Which city does the user live in?"),
    ]
    assert isinstance(messages[-1], HumanMessage)
    # It is not a turn of the conversation.
    assert len(agent.history) == 2


def test_an_invalid_answer_goes_back_to_the_model_with_its_problems() -> None:
    model = RecordingChatModel(
        messages=iter(["Nice city.", '{"name": ""}', '{"name": "Douala"}'])
    )
    agent = Agent(model)
    agent.chat("I live in Douala.")

    city = agent.extract("Which city does the user live in?", City)

    assert city == City(name="Douala")
    # The second attempt shows the model its own answer, then what is wrong.
    *_, answer, problems = model.received[2]
    assert (answer.type, answer.text) == ("ai", '{"name": ""}')
    assert problems.type == "human"
    assert "at least 1 character" in problems.text


def test_extract_gives_up_after_max_attempts() -> None:
    model = RecordingChatModel(
        messages=iter(["Nice city.", '{"name": ""}', '{"name": ""}', "unused"])
    )
    agent = Agent(model)
    agent.chat("I live in Douala.")

    with pytest.raises(ExtractionError, match="within 2 attempt"):
        agent.extract("Which city does the user live in?", City, max_attempts=2)

    assert len(model.received) == 3  # the chat turn, then 2 attempts


def test_extract_needs_at_least_one_attempt() -> None:
    agent = Agent(RecordingChatModel(messages=iter([])))

    with pytest.raises(ValueError, match="max_attempts must be at least 1"):
        agent.extract("Anything?", City, max_attempts=0)


def test_extract_sees_the_summary_of_the_removed_turns() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                "Hello.",
                "The user lives in Douala.",  # the summary, at the start of turn 2
                "Noted.",
                '{"name": "Douala"}',
            ]
        )
    )
    agent = Agent(model, max_history_tokens=1, keep_recent_turns=1)
    agent.chat("I live in Douala.")
    agent.chat("I like football.")

    agent.extract("Which city does the user live in?", City)

    system = model.received[3][0]
    assert isinstance(system, SystemMessage)
    assert "The user lives in Douala." in system.text
