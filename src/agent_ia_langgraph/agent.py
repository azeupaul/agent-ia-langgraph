"""Conversational agent built as a LangGraph graph."""

from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from dataclasses import dataclass
from itertools import count
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt

DEFAULT_SYSTEM_PROMPT = (
    "You are an assistant that helps users solve problems.\n"
    "Always reply in the language of the user's latest message.\n"
    "Use the available tools whenever they can provide information you do "
    "not have, such as the current date or time.\n"
    "Never make up real-time or live information. If no tool can provide "
    "it, say plainly that you cannot know it."
)

DECLINED_MESSAGE = (
    "The user declined to run this tool. Do not retry it unless the user asks."
)
"""What the model reads when the user declines one of its tool calls."""


class _AgentState(MessagesState):
    """The graph state: the conversation, and the decisions of the last review."""

    declined: list[str | None]
    """The ids of the tool calls the user declined, set by the review node."""


@dataclass(frozen=True)
class TextChunk:
    """A piece of the model's reply, as it is generated."""

    text: str


@dataclass(frozen=True)
class Reply:
    """The whole reply of the model, which ends the turn."""

    text: str


@dataclass(frozen=True)
class ModelCalled:
    """The model has answered one call, with what it cost in tokens."""

    number: int
    """The call's number in the stream, from 1. A resumed turn counts again."""
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ToolRequested:
    """The model asks for a tool call, before it runs or waits for approval."""

    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolDone:
    """A tool call has run, or was declined."""

    name: str
    result: str
    failed: bool
    """Whether the tool raised an error or the user declined the call."""


@dataclass(frozen=True)
class ApprovalRequest:
    """Tool calls that wait for the user's approval before they run.

    `Agent.chat` returns it instead of a reply when the model asks for a tool
    to confirm. The turn is paused: `Agent.resume` goes on with it, and
    `Agent.cancel` drops it.
    """

    calls: list[ToolCall]
    """The calls to approve, each with its name, arguments and id."""


Event = TextChunk | ModelCalled | ToolRequested | ToolDone | Reply | ApprovalRequest
"""Everything a turn's stream yields, in the order it happens."""


class Agent:
    """Chat agent that remembers the conversation and can use tools.

    Each turn runs a graph: the model is called and, while it asks for
    tools, they run and their results go back to it. A checkpointer saves
    the messages under a thread id after each run, so the next turn sends
    the whole conversation to the model again.
    """

    def __init__(
        self,
        model: BaseChatModel,
        *,
        tools: Sequence[BaseTool] = (),
        confirm_tools: Collection[str] = (),
        system_prompt: str | None = None,
        max_iterations: int = 10,
    ) -> None:
        """Create an agent with an empty conversation.

        Args:
            model: The chat model that answers, such as `ChatGoogleGenerativeAI`.
            tools: Tools the model may ask to run, such as `calculate`. Each
                requested tool runs and its result goes back to the model, until it
                answers with text. With no tools, the model only answers.
            confirm_tools: The names of the tools that need the user's approval
                before they run, such as "write_note". A call to one of them
                pauses the turn: `chat` returns an `ApprovalRequest`.
            system_prompt: Instructions sent before the conversation on every model
                call. They are not stored in the conversation. None sends none.
            max_iterations: The most model calls in one turn. A turn that needs
                more raises GraphRecursionError and is cancelled, so the
                conversation is left as it was. It guards against a model that
                keeps asking for tools.
        """
        self._model: Runnable[LanguageModelInput, BaseMessage] = (
            model.bind_tools(tools) if tools else model
        )
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._confirm_tools = frozenset(confirm_tools)
        self.reset()

        graph_builder = StateGraph(_AgentState, input_schema=MessagesState)
        graph_builder.add_node("call_model", self._call_model)
        graph_builder.add_edge(START, "call_model")
        if tools:
            tool_node = ToolNode(
                tools, handle_tool_errors=True, wrap_tool_call=self._skip_declined
            )
            graph_builder.add_node("tools", tool_node)
            graph_builder.add_node("review_tool_calls", self._review_tool_calls)
            graph_builder.add_conditional_edges(
                "call_model", tools_condition, {"tools": "review_tool_calls", END: END}
            )
            graph_builder.add_edge("review_tool_calls", "tools")
            graph_builder.add_edge("tools", "call_model")
        else:
            graph_builder.add_edge("call_model", END)

        self._graph = graph_builder.compile(checkpointer=InMemorySaver())

    def _call_model(self, state: MessagesState) -> dict[str, list[BaseMessage]]:
        """Graph node: send the conversation to the model.

        Args:
            state: The current state of the graph, with the conversation so far.

        Returns:
            The update to merge into the state: the model's reply, which the
            `add_messages` reducer appends to the conversation.
        """
        messages = state["messages"]
        if self._system_prompt is not None:
            messages = [SystemMessage(content=self._system_prompt), *messages]

        response = self._model.invoke(messages)

        return {"messages": [response]}

    def _review_tool_calls(self, state: _AgentState) -> dict[str, list[str | None]]:
        """Graph node: pause the turn if the model asks for a tool to confirm.

        The node does nothing before `interrupt`, because LangGraph runs it
        again from the start when the turn resumes.

        Args:
            state: The current state of the graph, ending with the model's
                reply that asks for tools.

        Returns:
            The update to merge into the state: the ids of the calls the user
            declined, none if no call needed approval.
        """
        reply = state["messages"][-1]
        assert isinstance(reply, AIMessage)
        calls = [
            call for call in reply.tool_calls if call["name"] in self._confirm_tools
        ]
        if not calls:
            return {"declined": []}
        approved = interrupt(calls)
        return {
            "declined": [call["id"] for call in calls if call["id"] not in approved]
        }

    def _skip_declined(
        self,
        request: ToolCallRequest,
        execute: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Tool node wrapper: run a tool call, unless the user declined it.

        Args:
            request: The tool call, with the graph state that holds the
                review's decisions.
            execute: Runs the tool call.

        Returns:
            The tool's result, or a refusal with an error status that tells
            the model the user declined the call.
        """
        call = request.tool_call
        if call["id"] in request.state["declined"]:
            return ToolMessage(
                content=DECLINED_MESSAGE,
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        return execute(request)

    def chat(self, user_prompt: str) -> str | ApprovalRequest:
        """Send a user message and return the model's reply.

        The message and the reply are added to the conversation,
        only if the turn succeeds.

        Args:
            user_prompt: What the user typed.

        Returns:
            The text of the reply, without its other content blocks, or an
            `ApprovalRequest` if the model asks for a tool to confirm: the turn
            is then paused until `resume` or `cancel`.

        Raises:
            BaseException: Any error from the model, or an interruption such as
                Ctrl+C, is raised again once the turn is cancelled: the
                conversation is left as it was.
        """
        return self._outcome(self.chat_stream(user_prompt))

    def chat_stream(self, user_prompt: str) -> Generator[Event]:
        """Send a user message and yield the reply as it is generated.

        Same as `chat`, but the reply comes in pieces.

        Args:
            user_prompt: What the user typed.

        Yields:
            The pieces of the reply, then the whole `Reply`, or an
            `ApprovalRequest` if the model asks for a tool to confirm.

        Raises:
            BaseException: Any error from the model, or an interruption such as
                Ctrl+C, is raised again once the turn is cancelled.
        """
        self._before_turn: set[str | None] = {message.id for message in self.history}
        return self._stream({"messages": [HumanMessage(user_prompt)]})

    def resume(self, approved: Collection[str]) -> str | ApprovalRequest:
        """Go on with a turn paused by an `ApprovalRequest`.

        The approved calls run, the others are declined, and the model goes on
        with the turn.

        Args:
            approved: The ids of the calls the user approved, taken from the
                `ApprovalRequest`.

        Returns:
            The text of the reply, or a new `ApprovalRequest` if the model asks
            for another tool to confirm.

        Raises:
            BaseException: Any error from the model, or an interruption such as
                Ctrl+C, is raised again once the whole turn is cancelled.
        """
        return self._outcome(self.resume_stream(approved))

    def resume_stream(self, approved: Collection[str]) -> Generator[Event]:
        """Go on with a paused turn and yield the reply as it is generated.

        Same as `resume`, but the reply comes in pieces.

        Args:
            approved: The ids of the calls the user approved, taken from the
                `ApprovalRequest`.

        Yields:
            The pieces of the reply, then the whole `Reply`, or a new
            `ApprovalRequest` if the model asks for another tool to confirm.

        Raises:
            BaseException: Any error from the model, or an interruption such as
                Ctrl+C, is raised again once the whole turn is cancelled.
        """
        return self._stream(Command(resume=list(approved)))

    def cancel(self) -> None:
        """Drop a turn paused by an `ApprovalRequest`.

        None of the paused calls run, and the conversation is left as it was
        before the turn: the next message starts a new turn. Without a paused
        turn, it does nothing.
        """
        if not self._graph.get_state(self._config).interrupts:
            return
        self._cancel(self._before_turn)

    @staticmethod
    def _trace(
        updates: dict[str, Any], numbers: Iterator[int]
    ) -> Iterator[ModelCalled | ToolRequested | ToolDone]:
        """Turn the updates of the graph's nodes into tool events.

        Args:
            updates: The updates of the nodes that just ran, by node name.
            numbers: Gives the number of each model call in the turn.

        Yields:
            A `ModelCalled` for each reply of the model, a `ToolRequested` for
            each call it asks for, and a `ToolDone` for each result of the tool
            node.
        """
        for node, update in updates.items():
            if node == "call_model":
                for message in update["messages"]:
                    usage = message.usage_metadata or {}
                    yield ModelCalled(
                        number=next(numbers),
                        input_tokens=usage.get("input_tokens", 0),
                        output_tokens=usage.get("output_tokens", 0),
                    )
                    for call in message.tool_calls:
                        yield ToolRequested(name=call["name"], args=call["args"])
            elif node == "tools":
                for message in update["messages"]:
                    yield ToolDone(
                        name=message.name,
                        result=message.text,
                        failed=message.status == "error",
                    )

    @staticmethod
    def _outcome(
        events: Iterable[Event],
    ) -> str | ApprovalRequest:
        """Read a turn's events to the end and return how the turn ended.

        Args:
            events: The events of a turn, which always end with a `Reply` or
                an `ApprovalRequest`.

        Returns:
            The text of the reply, or the `ApprovalRequest` of a paused turn.
        """
        outcome: Reply | ApprovalRequest | None = None
        for event in events:
            if isinstance(event, Reply | ApprovalRequest):
                outcome = event
        assert outcome is not None, "a turn always ends with a reply or a request"
        return outcome.text if isinstance(outcome, Reply) else outcome

    def _stream(self, graph_input: MessagesState | Command[Any]) -> Generator[Event]:
        """Run the graph and yield the turn's events as they come.

        Args:
            graph_input: The new user message, or the `Command` that resumes
                a paused turn.

        Yields:
            The pieces of the reply, then the whole `Reply`, or an
            `ApprovalRequest` if the turn pauses.

        Raises:
            BaseException: Any error is raised again once the whole turn is
                cancelled.
        """
        numbers = count(start=1)
        try:
            for part in self._graph.stream(
                graph_input,
                self._config,
                stream_mode=["messages", "updates"],
                version="v2",
            ):
                if part["type"] == "messages":
                    chunk, metadata = part["data"]
                    # Every node's messages come here, the tool results too:
                    # only the answering model's text is the reply.
                    if metadata["langgraph_node"] == "call_model" and chunk.text:
                        yield TextChunk(text=chunk.text)
                elif part["type"] == "updates":
                    yield from self._trace(part["data"], numbers)
        except BaseException:
            self._cancel(self._before_turn)
            raise

        snapshot = self._graph.get_state(self._config)
        if snapshot.interrupts:
            yield ApprovalRequest(calls=snapshot.interrupts[0].value)
            return
        yield Reply(text=snapshot.values["messages"][-1].text)

    @property
    def history(self) -> list[BaseMessage]:
        """The conversation so far, oldest message first.

        The system prompt is not part of it: it is sent to the model on every
        call but never stored.
        """
        snapshot = self._graph.get_state(self._config)

        return list(snapshot.values.get("messages", []))

    def reset(self) -> None:
        """Start a new conversation.

        The next turns use a new thread id. The previous conversation is not
        deleted: it stays in the checkpointer, but the agent no longer reads it.
        """
        self._before_turn = set()
        self._config: RunnableConfig = {
            "configurable": {"thread_id": str(uuid4())},
            # LangGraph counts graph steps, not model calls: each model call
            # takes three steps (the model, the review of its tool calls, the
            # tools), and the last one only the first. n model calls thus take
            # 3n - 2 steps, and the limit must be one more.
            "recursion_limit": 3 * self._max_iterations - 1,
        }

    def _cancel(self, before: set[str | None]) -> None:
        """Remove every message a failed turn added to the conversation.

        LangGraph saves each step in a checkpoint, so a failed turn leaves its
        messages behind: the user message, and any tool requests and results.
        The messages to remove are those whose ids were not there before the
        turn, so only messages that exist are removed. The removal goes through
        the `add_messages` reducer.

        Args:
            before: The ids of the messages before the turn.
        """
        # A stream closed during a step leaves that step's writes pending:
        # get_state shows them, but update_state would not find them. An empty
        # update drops them, so that history only shows saved messages.
        self._graph.update_state(self._config, None)
        added = {
            message.id
            for message in self.history
            if message.id is not None and message.id not in before
        }
        if added:
            self._graph.update_state(
                self._config,
                {"messages": [RemoveMessage(id=message_id) for message_id in added]},
            )
