"""Evaluation: run cases with the real agent and record what it did."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from agent_ia_langgraph.agent import (
    DEFAULT_SYSTEM_PROMPT,
    Agent,
    ApprovalRequest,
    ModelCalled,
    Reply,
    ToolRequested,
)
from agent_ia_langgraph.tools import TOOLS_TO_CONFIRM, build_tools


class Case(BaseModel):
    """A request to run with the agent, and how to grade what it does."""

    name: str
    """A short id, unique in the cases file, shown in the report."""
    kind: Literal["chat", "plan"]
    """Whether the request is sent as a chat turn or as a /plan."""
    request: str
    """What the user asks, word for word."""


@dataclass(frozen=True)
class Run:
    """What the agent did on one run of a case: what the grading reads."""

    answer: str
    """The final answer given to the user."""
    tool_calls: list[ToolRequested]
    """The tool calls the model asked for, in order: the trajectory."""
    model_calls: int
    input_tokens: int
    output_tokens: int


def run_case(case: Case, model: BaseChatModel) -> Run:
    """Run a case once with the real agent, and record what it did.

    The agent has the chat's tools and system prompt. The notes it writes go
    to a temporary folder, deleted after the run.
    The tool calls that wait for approval are all approved: there is nobody
    to ask, and the evaluation measures what the model does.

    Args:
        case: The case to run.
        model: The chat model that answers: Gemini, or a fake in the tests.

    Returns:
        The answer, the tool calls in order, and the cost of the run.
    """
    answer = ""
    tool_calls: list[ToolRequested] = []
    model_calls = input_tokens = output_tokens = 0
    with TemporaryDirectory() as notes_dir:
        agent = Agent(
            model,
            tools=build_tools(Path(notes_dir)),
            confirm_tools=TOOLS_TO_CONFIRM,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
        )
        events = agent.chat_stream(case.request)
        while True:
            request: ApprovalRequest | None = None
            for event in events:
                if isinstance(event, ToolRequested):
                    tool_calls.append(event)
                elif isinstance(event, ModelCalled):
                    model_calls += 1
                    input_tokens += event.input_tokens
                    output_tokens += event.output_tokens
                elif isinstance(event, Reply):
                    answer = event.text
                elif isinstance(event, ApprovalRequest):
                    request = event
            if request is None:
                break
            # Nobody to ask during an evaluation: every call is approved.
            events = agent.resume_stream(
                {call["id"] for call in request.calls if call["id"] is not None}
            )
    return Run(answer, tool_calls, model_calls, input_tokens, output_tokens)
