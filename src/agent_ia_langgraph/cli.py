"""Terminal chat with the agent."""

import os
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agent_ia_langgraph.agent import (
    DEFAULT_SYSTEM_PROMPT,
    Agent,
    ApprovalRequest,
    Event,
    HistorySummarized,
    ModelCalled,
    Reply,
    SummaryFailed,
    TextChunk,
    ToolDone,
    ToolRequested,
)
from agent_ia_langgraph.planning import (
    PlanEvent,
    PlanReview,
    PlanRevised,
    PlanRunner,
    StepResult,
    StepStarted,
)
from agent_ia_langgraph.tasks import TaskList
from agent_ia_langgraph.tools import TOOLS_TO_CONFIRM, build_tools

EXIT_COMMANDS = {"/quit", "/exit"}
PLAN_COMMAND = "/plan"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_DISPLAY_LENGTH = 80
NOTES_DIR = Path("notes")


def shorten(text: str, max_length: int = MAX_DISPLAY_LENGTH) -> str:
    """Return the text on one line, cut with "…" if it is longer than max_length."""
    text = " ".join(text.split())
    if len(text) > max_length:
        text = text[: max_length - 1] + "…"

    return text


def format_call(name: str, args: dict[str, Any]) -> str:
    """Return a tool call as the user reads it, such as write_note(title='A')."""
    arguments = ", ".join(f"{key}={value!r}" for key, value in args.items())
    return f"{name}({shorten(arguments)})"


class ChatCli:
    """Terminal chat loop around an agent.

    It reads the user's messages, sends them to the agent and prints the
    replies. The agent is created and configured by the caller.
    """

    def __init__(self, agent: Agent) -> None:
        """Create a chat around an agent.

        Args:
            agent: The agent that answers, already configured.
        """
        self._agent = agent
        self._planner = PlanRunner(agent)
        self._commands: dict[str, Callable[[], None]] = {
            "/history": self._show_history,
            "/reset": self._reset,
            "/trace": self._toggle_trace,
            "/tasks": self._show_tasks,
        }
        self._tracing = False

    def run(self) -> None:
        """Chat until the user leaves.

        The user leaves with /quit, /exit, Ctrl+D, or Ctrl+C at the prompt.
        Ctrl+C during a request cancels only that request. A failed request
        prints the error and the chat goes on; the conversation is left as it
        was before the request. A tool that needs approval is run only if the
        user answers yes; Ctrl+C or Ctrl+D at the question cancels the request.
        /plan <request> plans the request, asks for the plan's approval, then
        runs it step by step; the conversation gets only the request and the
        final answer.
        """
        print("Welcome to your agent with LangGraph!")
        print("Available Commands:")
        print(" - /history to view the conversation history")
        print(" - /reset to start a new conversation")
        print(" - /trace to show or hide what the agent does")
        print(" - /tasks to list the tasks mentioned in the conversation")
        print(" - /plan <request> to plan a request, then run it step by step")
        print(" - /quit or /exit to end the session")
        print("Type your message and press Enter to send it.\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                break

            if not user_input:
                continue

            if user_input.lower() in EXIT_COMMANDS:
                break

            command = self._commands.get(user_input.lower())
            if command is not None:
                command()
                continue

            name, _, argument = user_input.partition(" ")
            try:
                if name.lower() == PLAN_COMMAND:
                    self._plan(argument.strip())
                else:
                    self._send(user_input)
            except (KeyboardInterrupt, EOFError):
                self._agent.cancel()
                print("\n[request cancelled]")
            except Exception as error:
                print(f"\n[error] {error}")

        print("Goodbye!")

    def _send(self, user_input: str) -> None:
        """Send a message and show the reply, asking for approvals on the way.

        Args:
            user_input: What the user typed.
        """
        events = self._agent.chat_stream(user_input)
        while True:
            outcome = self._show(events)
            if isinstance(outcome, Reply):
                return
            events = self._agent.resume_stream(self._ask_approval(outcome))

    def _show(self, events: Generator[Event]) -> Reply | ApprovalRequest:
        """Print the reply as it comes, and return how the stream ended.

        Closing the stream, even on Ctrl+C, cancels a turn left unfinished.

        Args:
            events: The events of a turn, or of its resumed part.

        Returns:
            The whole reply, or the calls waiting for approval.
        """
        writing = False
        try:
            for event in events:
                if isinstance(event, TextChunk):
                    if not writing:
                        print("AI: ", end="")
                        writing = True
                    print(event.text, end="", flush=True)
                elif isinstance(event, Reply | ApprovalRequest):
                    if writing:
                        print()
                    return event
                elif self._tracing:
                    if writing:
                        print()
                        writing = False
                    print(self._describe(event))
        finally:
            events.close()
        raise RuntimeError("The stream ended without a reply")

    def _ask_approval(self, request: ApprovalRequest) -> set[str]:
        """Ask the user to approve each tool call of the request.

        Args:
            request: The calls waiting for approval.

        Returns:
            The ids of the approved calls. Any answer but yes declines.
        """
        approved = set()
        for call in request.calls:
            print(
                "[approval] The model wants to run "
                f"{format_call(call['name'], call['args'])}"
            )
            answer = input("Allow it? [y/N] ").strip().lower()
            if answer in {"y", "yes"} and call["id"] is not None:
                approved.add(call["id"])
        return approved

    def _plan(self, request: str) -> None:
        """Plan a request, ask for the plan's approval, then run it step by step.

        Args:
            request: What the user wants done, typed after /plan.
        """
        if not request:
            print(f"[usage] {PLAN_COMMAND} <what you want done>")
            return
        events = self._planner.run_stream(request)
        while True:
            outcome = self._show_plan(events)
            if isinstance(outcome, PlanReview):
                approved = self._ask_plan_approval(outcome)
                events = self._planner.approve_plan_stream(approved)
            elif isinstance(outcome, ApprovalRequest):
                events = self._planner.resume_stream(self._ask_approval(outcome))
            else:
                print(f"AI: {outcome.text}" if outcome else "[plan dropped]")
                return

    def _show_plan(
        self, events: Generator[PlanEvent]
    ) -> PlanReview | ApprovalRequest | Reply | None:
        """Print a plan's progress, and return how the stream ended.

        The steps and the revisions of the plan are always shown; the model
        calls and tool calls only with /trace.

        Args:
            events: The events of a plan, or of its resumed part.

        Returns:
            The plan to approve, the calls waiting for approval, the final
            answer, or None if the user dropped the plan.
        """
        try:
            for event in events:
                if isinstance(event, PlanReview | ApprovalRequest | Reply):
                    return event
                if isinstance(event, StepStarted):
                    print(f"[step {event.number}] {event.description}")
                elif isinstance(event, StepResult):
                    print(f"    = {shorten(event.result)}")
                elif isinstance(event, PlanRevised):
                    steps = "; ".join(step.description for step in event.steps)
                    print(f"[plan revised] {shorten(steps)}")
                elif self._tracing:
                    print(self._describe(event))
        finally:
            events.close()
        return None

    @staticmethod
    def _ask_plan_approval(review: PlanReview) -> bool:
        """Show the plan and ask the user to approve it.

        Args:
            review: The plan waiting for approval.

        Returns:
            Whether the user approves the plan. Any answer but yes drops it.
        """
        print(f"[plan] {review.plan.goal}")
        for line in review.plan.lines():
            print(f"  {line}")
        return input("Run this plan? [y/N] ").strip().lower() in {"y", "yes"}

    def _reset(self) -> None:
        """Start a new conversation.

        The previous one is not deleted: it stays in the agent's checkpointer.
        """
        self._agent.reset()
        print("[conversation reset]")

    def _toggle_trace(self) -> None:
        """Show or hide the model calls and tool calls during a reply."""
        self._tracing = not self._tracing
        print(f"[trace {'on' if self._tracing else 'off'}]")

    @staticmethod
    def _describe(
        event: HistorySummarized
        | SummaryFailed
        | ModelCalled
        | ToolRequested
        | ToolDone,
    ) -> str:
        """Return a trace line for an event of the agent."""
        if isinstance(event, HistorySummarized):
            return (
                f"    ~~> history summarized: {event.summarized} messages "
                f"replaced, {event.kept} kept"
            )
        if isinstance(event, SummaryFailed):
            return f"    ~~> summary failed: {event.error}, history kept unchanged"
        if isinstance(event, ModelCalled):
            return (
                f"    <-- model call #{event.number}: "
                f"{event.input_tokens} tokens in, {event.output_tokens} out"
            )
        if isinstance(event, ToolRequested):
            return f"    --> {format_call(event.name, event.args)}"
        status = "error" if event.failed else "ok"
        return f"    <-- {event.name} {status}: {shorten(event.result)}"

    def _show_history(self) -> None:
        """Display the entire conversation, with the oldest messages first.

        The summary of the removed turns comes first, if any. The system prompt
        is not displayed, long messages are truncated, and a tool request shows
        the calls it asks for.
        """
        messages = self._agent.history
        summary = self._agent.summary
        if not messages and not summary:
            print("[no conversation history]")
            return

        if summary:
            print(f"[summary] {shorten(summary)}")

        for message in messages:
            if isinstance(message, AIMessage) and message.tool_calls:
                calls = ", ".join(
                    format_call(call["name"], call["args"])
                    for call in message.tool_calls
                )
                print(f"[ai] → {calls}")
            else:
                print(f"[{message.type}] {shorten(message.text)}")

    def _show_tasks(self) -> None:
        """Ask the model for the tasks mentioned in the conversation, and list them.

        The most urgent tasks come first. The request is not added to the
        conversation.
        """
        if not self._agent.history and not self._agent.summary:
            print("[no conversation yet]")
            return

        try:
            task_list = self._agent.extract(TaskList.INSTRUCTION, TaskList)
        except KeyboardInterrupt:
            print("\n[request cancelled]")
            return
        except Exception as error:
            print(f"[error] {error}")
            return

        if not task_list.tasks:
            print("[no tasks found]")
            return

        print(f"Tasks ({len(task_list.tasks)}):")
        for line in task_list.lines():
            print(f"  {line}")


def main() -> None:
    """Start the terminal chat with Gemini.

    The configuration comes from the environment, which the .env file can
    fill: GEMINI_API_KEY (required) and GEMINI_MODEL (optional). A missing
    key stops the program with a config error; an invalid key only fails
    at the first request. Notes written by the model go to the notes folder,
    each after the user's approval.
    MAX_HISTORY_TOKENS (optional) turns on the summary of the old turns
    past that many tokens.
    """
    load_dotenv()
    max_history_tokens = os.getenv("MAX_HISTORY_TOKENS")
    try:
        model = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
        agent = Agent(
            model,
            tools=build_tools(NOTES_DIR),
            confirm_tools=TOOLS_TO_CONFIRM,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            max_history_tokens=int(max_history_tokens) if max_history_tokens else None,
        )
    except ValueError as error:
        raise SystemExit(f"[config error] {error}") from error

    ChatCli(agent).run()
