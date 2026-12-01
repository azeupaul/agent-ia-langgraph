from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent_ia_langgraph.agent import Agent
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
