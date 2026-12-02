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
    get_buffer_string,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt
from pydantic import BaseModel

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

SUMMARY_INSTRUCTION = (
    "You summarize a conversation between a user and an assistant, so that "
    "the assistant can go on with it without the original messages.\n"
    "Keep every fact, decision, name, number and open question that may "
    "matter later, including what the tools returned. Leave out greetings "
    "and small talk.\n"
    "Write in the language of the conversation, as short paragraphs or "
    "bullet points. Reply with the summary only."
)
"""The instructions of the model call that summarizes the old turns."""

SUMMARY_PREFIX = "Summary of the earlier conversation:\n"
"""Put before the summary, in the system prompt and in the next summary request."""

EXTRACT_INSTRUCTION = (
    "You extract information from the conversation into JSON that follows "
    "the given schema.\n"
    "Use only what the conversation says: never make anything up. When a "
    "value is not given, leave it empty if the schema allows it."
)
"""The instructions of the model call that extracts structured information."""


class _AgentState(MessagesState):
    """The graph state: the conversation, and the decisions of the last review."""

    declined: list[str | None]
    """The ids of the tool calls the user declined, set by the review node."""

    summary: str
    """The summary of the turns removed from the conversation, if any."""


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
class HistorySummarized:
    """The old turns were replaced by a summary, at the start of the turn."""

    summarized: int
    """How many messages the summary replaced."""
    kept: int
    """How many messages were kept as they are."""


@dataclass(frozen=True)
class SummaryFailed:
    """The summary failed: the conversation is kept whole for now."""

    error: str


class ExtractionError(Exception):
    """The model gave no valid answer within the allowed attempts."""


@dataclass(frozen=True)
class ApprovalRequest:
    """Tool calls that wait for the user's approval before they run.

    `Agent.chat` returns it instead of a reply when the model asks for a tool
    to confirm. The turn is paused: `Agent.resume` goes on with it, and
    `Agent.cancel` drops it.
    """

    calls: list[ToolCall]
    """The calls to approve, each with its name, arguments and id."""


Event = (
    TextChunk
    | HistorySummarized
    | SummaryFailed
    | ModelCalled
    | ToolRequested
    | ToolDone
    | Reply
    | ApprovalRequest
)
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
        max_history_tokens: int | None = None,
        keep_recent_turns: int = 2,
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
            max_history_tokens: Beyond this many tokens in the old turns, those
                before the `keep_recent_turns` last ones, they are replaced by a
                summary at the start of the next turn. The summary goes in the
                system prompt. None never summarizes.
            keep_recent_turns: The most recent turns kept as they are when the
                conversation is summarized.

        Raises:
            ValueError: If max_history_tokens, when given, or keep_recent_turns
                is less than 1.
        """
        if max_history_tokens is not None and max_history_tokens < 1:
            raise ValueError(
                f"max_history_tokens must be at least 1, got {max_history_tokens}"
            )
        if keep_recent_turns < 1:
            raise ValueError(
                f"keep_recent_turns must be at least 1, got {keep_recent_turns}"
            )
        self._model: Runnable[LanguageModelInput, BaseMessage] = (
            model.bind_tools(tools) if tools else model
        )
        self._system_prompt = system_prompt
        self._max_iterations = max_iterations
        self._tools = list(tools)
        # The summary and the extraction need the model without tools.
        self._model_without_tools = model
        self._max_history_tokens = max_history_tokens
        self._keep_recent_turns = keep_recent_turns
        self._confirm_tools = frozenset(confirm_tools)
        self.reset()

        graph_builder = StateGraph(_AgentState, input_schema=MessagesState)
        graph_builder.add_node("call_model", self._call_model)
        graph_builder.add_node("summarize_history", self._summarize_history)
        graph_builder.add_edge(START, "summarize_history")
        graph_builder.add_edge("summarize_history", "call_model")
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

        self._graph_builder = graph_builder
        self._graph = graph_builder.compile(checkpointer=InMemorySaver())

    def _call_model(self, state: _AgentState) -> dict[str, list[BaseMessage]]:
        """Graph node: send the conversation to the model.

        Args:
            state: The current state of the graph, with the conversation so far.

        Returns:
            The update to merge into the state: the model's reply, which the
            `add_messages` reducer appends to the conversation.
        """
        messages = state["messages"]
        sections = [self._system_prompt] if self._system_prompt else []
        if state.get("summary"):
            sections.append(SUMMARY_PREFIX + state["summary"])
        if sections:
            messages = [SystemMessage(content="\n\n".join(sections)), *messages]

        response = self._model.invoke(messages)

        return {"messages": [response]}

    def _summarize_history(self, state: _AgentState) -> dict[str, Any]:
        """Graph node: replace the old turns with a summary, past the threshold.

        It runs at the start of each turn. Only the turns a summary can remove
        count toward the threshold: not the kept turns, nor the system prompt,
        nor the summary itself. So a summary can never be needed again right
        after one.

        Args:
            state: The current state of the graph, with the new user message.

        Returns:
            The update to merge into the state: the new summary and the removal
            of the old turns, or nothing below the threshold or if the summary
            fails.
        """
        if self._max_history_tokens is None:
            return {}
        messages = state["messages"]
        starts = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, HumanMessage)
        ]
        if len(starts) <= self._keep_recent_turns:
            return {}
        old = messages[: starts[-self._keep_recent_turns]]
        if count_tokens_approximately(old) <= self._max_history_tokens:
            return {}

        transcript = get_buffer_string(old)
        if state.get("summary"):
            transcript = f"{SUMMARY_PREFIX}{state['summary']}\n\n{transcript}"
        try:
            reply = self._model_without_tools.invoke(
                [SystemMessage(content=SUMMARY_INSTRUCTION), HumanMessage(transcript)]
            )
        except Exception as error:
            # The user's message is waiting: a failed summary must not fail
            # the turn. The next turn tries again.
            get_stream_writer()(SummaryFailed(error=str(error)))
            return {}

        get_stream_writer()(
            HistorySummarized(summarized=len(old), kept=len(messages) - len(old))
        )

        return {
            "summary": reply.text,
            "messages": [RemoveMessage(id=message.id) for message in old if message.id],
        }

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
        self._before_turn: RunnableConfig | None = self._graph.get_state(
            self._config
        ).config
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
        self._cancel()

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
                stream_mode=["messages", "updates", "custom"],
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
                elif part["type"] == "custom":
                    yield part["data"]
        except BaseException:
            self._cancel()
            raise

        snapshot = self._graph.get_state(self._config)
        if snapshot.interrupts:
            yield ApprovalRequest(calls=snapshot.interrupts[0].value)
            return
        yield Reply(text=snapshot.values["messages"][-1].text)

    def extract[T: BaseModel](
        self,
        instruction: str,
        schema: type[T],
        *,
        max_attempts: int = 3,
        instructions: str = EXTRACT_INSTRUCTION,
    ) -> T:
        """Ask a question about the conversation and get the answer as an object.

        The model sees the summary and the conversation, then the instruction,
        and answers with JSON that follows the schema. It has no tools, and the
        question is not added to the conversation.

        Args:
            instruction: What to extract, such as "List the tasks I mentioned".
            schema: The Pydantic model the answer must follow.
            max_attempts: The most requests, the first one included.
            instructions: The system prompt of the request, such as the
                planner's. Defaults to EXTRACT_INSTRUCTION.

        Returns:
            The answer, as an instance of the schema.

        Raises:
            ValueError: If max_attempts is less than 1.
            ExtractionError: If the answer is still invalid after max_attempts
                requests.
        """
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        sections = [instructions]
        if self.summary:
            sections.append(SUMMARY_PREFIX + self.summary)
        request = [
            SystemMessage(content="\n\n".join(sections)),
            *self.history,
            HumanMessage(instruction),
        ]
        structured = self._model_without_tools.with_structured_output(
            schema, method="json_schema", include_raw=True
        )
        for _ in range(max_attempts):
            result = structured.invoke(request)
            assert isinstance(result, dict)
            if result["parsing_error"] is None:
                parsed: T = result["parsed"]
                return parsed
            problems = str(result["parsing_error"])
            # Show the model its own answer and what is wrong with it.
            request += [
                result["raw"],
                HumanMessage(
                    "Your answer does not follow the schema:\n"
                    f"{problems}\n"
                    "Answer again with the corrected JSON only."
                ),
            ]
        raise ExtractionError(
            f"No valid answer within {max_attempts} attempt(s):\n{problems}"
        )

    @property
    def history(self) -> list[BaseMessage]:
        """The conversation so far, oldest message first.

        The system prompt is not part of it: it is sent to the model on every
        call but never stored.
        """
        snapshot = self._graph.get_state(self._config)

        return list(snapshot.values.get("messages", []))

    def as_subgraph(self) -> CompiledStateGraph[Any, None, Any, Any]:
        """Return the agent's graph, to run inside another graph.

        It has the same nodes as the chat, but no checkpointer of its own: it
        uses the parent graph's, so a tool call waiting for approval pauses
        the parent too. It starts from the messages it is given, and never
        reads or changes the chat's conversation.

        Returns:
            The compiled graph, which takes and returns {"messages": [...]}.
        """
        return self._graph_builder.compile()

    @property
    def tool_descriptions(self) -> str:
        """The agent's tools, one per line with its description, for a prompt.

        A planner reads it to plan steps the tools can do.
        """
        return "\n".join(f"- {tool.name}: {tool.description}" for tool in self._tools)

    def remember(self, request: str, answer: str) -> None:
        """Add an exchange to the conversation, as if it were a turn.

        A plan uses it to leave its request and final answer in the chat,
        without the prompts and messages of its steps.

        Args:
            request: What the user asked.
            answer: The answer they got.
        """
        self._graph.update_state(
            self._config, {"messages": [HumanMessage(request), AIMessage(answer)]}
        )

    @property
    def summary(self) -> str:
        """The summary of the turns removed from the conversation, or "" if none.

        It is not part of `history`: it is sent to the model in the system
        prompt.
        """
        snapshot = self._graph.get_state(self._config)

        return str(snapshot.values.get("summary", ""))

    def reset(self) -> None:
        """Start a new conversation.

        The next turns use a new thread id. The previous conversation is not
        deleted: it stays in the checkpointer, but the agent no longer reads it.
        """
        self._before_turn = None
        self._config: RunnableConfig = {
            "configurable": {"thread_id": str(uuid4())},
            # LangGraph counts graph steps, not model calls. A turn starts with
            # the summary step, then each model call takes three steps (the
            # model, the review of its tool calls, the tools) and the last one
            # only the first. n model calls thus take 3n - 1 steps, and the
            # limit must be one more.
            "recursion_limit": 3 * self._max_iterations,
        }

    def _cancel(self) -> None:
        """Bring the conversation back to where it was before the turn.

        LangGraph keeps every checkpoint of a thread, so the agent goes back to
        the one saved before the turn: a new checkpoint takes its values, the
        messages and the rest of the state. What the turn added, removed or
        left pending is gone. Before the first turn there is no checkpoint to
        go back to, and a new thread is just as empty.
        """
        before = self._before_turn
        if before is None or "checkpoint_id" not in before["configurable"]:
            self.reset()
            return
        self._graph.update_state(before, None)
