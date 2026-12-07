"""Planning: a request split into steps, revised after each step."""

from collections.abc import Collection, Generator, Iterable
from dataclasses import dataclass
from itertools import count
from typing import Any, Literal, Self, TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, model_validator

from agent_ia_langgraph.agent import (
    Agent,
    ApprovalRequest,
    ModelCalled,
    Reply,
    ToolDone,
    ToolRequested,
)

MAX_STEPS = 5
"""The most steps a plan may have, to keep plans short and cheap."""


class Step(BaseModel):
    """One step of a plan."""

    description: str = Field(
        min_length=1,
        description="One concrete action, in the user's language, that can be "
        "done with the available tools or by reasoning and writing.",
    )


class Plan(BaseModel):
    """A request split into a few ordered steps."""

    goal: str = Field(
        min_length=1,
        description="The user's request, restated in one sentence.",
    )
    steps: list[Step] = Field(
        min_length=1,
        max_length=MAX_STEPS,
        description=f"The steps to reach the goal, in order, {MAX_STEPS} at most. "
        "Do not add steps that are not needed.",
    )

    def lines(self) -> list[str]:
        """Return the steps, numbered, one per line."""
        return [
            f"{index}. {step.description}"
            for index, step in enumerate(self.steps, start=1)
        ]


class Replan(BaseModel):
    """What to do after a step: give the final answer, or go on with new steps."""

    answer: str | None = Field(
        default=None,
        description="The final answer to the goal, for the user, once no step "
        "is left to do. It answers each question of the request with the "
        "results found, even if a note keeps them too. Null while steps are "
        "left.",
    )
    steps: list[Step] = Field(
        default_factory=list,
        max_length=MAX_STEPS,
        description="The steps still to do: the planned ones, unless what the "
        "steps done found makes them wrong. Empty when the answer is given.",
    )

    @model_validator(mode="after")
    def _answer_or_steps(self) -> Self:
        """Check that the replan gives either the answer or the steps left."""
        if bool(self.answer) == bool(self.steps):
            raise ValueError("give either the final answer or the steps left, not both")
        return self


PLAN_INSTRUCTION = (
    "You plan how an assistant will handle the user's request, before it "
    "starts. Split the request into a few concrete steps, in order. Each "
    "step must be doable with the assistant's tools, or by reasoning and "
    "writing. Use the conversation as context. Never do the steps yourself: "
    "only plan them. A simple request needs a single step."
)
"""The system prompt of the request that makes the plan."""


REPLAN_INSTRUCTION = (
    "You check the progress of a plan after each step. You have no tools: "
    "you cannot get, compute or write anything yourself. Give the final "
    "answer to the user only when no step is left to do, or when what the "
    "steps done found makes every step left wrong. Otherwise, give the steps "
    "still to do. A step that does an action the user asked for, such as "
    "writing a note, or that computes with a tool, must still run: never "
    "skip it because you can guess its result. Change the steps left only "
    "if what was found makes them wrong. Never repeat a step already done. "
    "The final answer answers each question of the request with the results "
    "found, such as times and numbers, even if a note keeps them too: saying "
    "that a note was written is not enough."
)
"""The system prompt of the request that revises a plan after a step."""


@dataclass(frozen=True)
class PlanReview:
    """A plan that waits for the user's approval before any step runs."""

    plan: Plan


@dataclass(frozen=True)
class StepResult:
    """A step done, with what it found."""

    description: str
    result: str


@dataclass(frozen=True)
class StepStarted:
    """A step of the plan starts."""

    number: int
    """The step's place among the steps run, from 1."""
    description: str


@dataclass(frozen=True)
class PlanRevised:
    """The replanner changed the steps left, from what the steps done found."""

    steps: list[Step]
    """The new steps left, the next one first."""


type PlanEvent = (
    PlanReview
    | StepStarted
    | PlanRevised
    | StepResult
    | ModelCalled
    | ToolRequested
    | ToolDone
    | ApprovalRequest
    | Reply
)
"""What a plan's stream yields."""


class PlanError(Exception):
    """The plan did not reach an answer within the allowed steps."""


class _PlanInput(TypedDict):
    """What starts a plan: the user's request."""

    request: str


class _PlanState(_PlanInput):
    """The state of a plan's graph: the plan, the progress and the answer."""

    plan: Plan
    """The plan as the user approved it."""
    steps: list[Step]
    """The steps still to do, the next one first. A replan replaces them."""
    done: list[StepResult]
    """The steps done, in order, with what they found."""
    answer: str
    """The final answer, once the replanner gives it."""


class PlanRunner:
    """Plans a request, has the plan approved, then runs it step by step.

    The plan and the progress live in the state of a graph of their own,
    saved by a checkpointer, so a plan can pause for the user's approval.
    """

    def __init__(self, agent: Agent, *, max_steps_run: int = 2 * MAX_STEPS) -> None:
        """Create a runner that plans and runs with an agent.

        Args:
            agent: The agent whose model plans and whose graph runs the steps,
                with its tools and approvals.
            max_steps_run: The most steps a plan may run, replans included. It
                stops a replanner that keeps adding steps.
        """
        self._agent = agent
        self._max_steps_run = max_steps_run
        self._config: RunnableConfig = {}
        self._executor = agent.as_subgraph()
        builder = StateGraph(_PlanState, input_schema=_PlanInput)
        builder.add_node("plan", self._plan)
        builder.add_node("review_plan", self._review_plan)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "review_plan")
        builder.add_node("start_step", self._start_step)
        builder.add_node("execute_step", self._execute_step)
        builder.add_node("replan", self._replan)
        builder.add_edge("start_step", "execute_step")
        builder.add_edge("execute_step", "replan")
        self._graph = builder.compile(checkpointer=InMemorySaver())

    def _plan(self, state: _PlanState) -> dict[str, Any]:
        """Graph node: ask the model for a plan of the request.

        The model sees the conversation and the tools, but cannot call them.
        """
        tools = self._agent.tool_descriptions or "(none)"
        request = f"Available tools:\n{tools}\n\nRequest to plan: {state['request']}"
        plan = self._agent.extract(request, Plan, instructions=PLAN_INSTRUCTION)
        return {"plan": plan, "steps": plan.steps, "done": []}

    def _review_plan(
        self, state: _PlanState
    ) -> Command[Literal["start_step", "__end__"]]:
        """Graph node: pause until the user approves the plan, then go on or stop.

        Returns:
            Where to go next: the first step if the user approves the plan,
            the end of the graph otherwise.
        """
        if interrupt(state["plan"]):
            return Command(goto="start_step")
        return Command(goto="__end__")

    def _start_step(self, state: _PlanState) -> None:
        """Graph node: tell the stream that the next step starts.

        It is a node of its own because LangGraph runs the step's node again
        when a tool call in it was approved: the step would start twice.
        """
        write = get_stream_writer()
        write(StepStarted(len(state["done"]) + 1, state["steps"][0].description))

    def _execute_step(self, state: _PlanState) -> dict[str, Any]:
        """Graph node: run the next step with the agent's graph.

        The step starts from scratch, so its prompt carries the goal and what
        the steps done found. Nothing changes before the agent's graph runs:
        if a tool call in it waits for approval, LangGraph runs this node
        again on resume, and the agent's graph goes on where it stopped.
        The stream gets its StepResult after.

        Returns:
            The update to merge into the state: the steps left, and the steps
            done with the new one.
        """
        step, *rest = state["steps"]
        write = get_stream_writer()
        prompt = (
            f"{self._progress(state['plan'].goal, state['done'])}\n"
            f"Do this step now, and only this step: {step.description}"
        )
        output = self._executor.invoke({"messages": [HumanMessage(prompt)]})
        done = StepResult(step.description, output["messages"][-1].text)
        write(done)
        return {"steps": rest, "done": [*state["done"], done]}

    def _replan(self, state: _PlanState) -> Command[Literal["start_step", "__end__"]]:
        """Graph node: after a step, give the answer or revise the steps left.

        With the final answer, the request and the answer go into the
        chat's conversation.
        With steps left that differ from those planned, the stream gets a
        PlanRevised event.

        Returns:
            The end of the graph with the final answer, or the next step with
            the revised steps left.

        Raises:
            PlanError: If the replanner wants more steps once max_steps_run
                steps have run.
        """
        left = "".join(f"- {step.description}\n" for step in state["steps"])
        request = (
            f"{self._progress(state['plan'].goal, state['done'])}\n"
            f"Steps left in the plan:\n{left or '(none)'}"
        )
        replan = self._agent.extract(request, Replan, instructions=REPLAN_INSTRUCTION)
        if replan.answer:
            self._agent.remember(state["request"], replan.answer)
            return Command(goto="__end__", update={"answer": replan.answer})

        if len(state["done"]) >= self._max_steps_run:
            raise PlanError(
                f"The plan did not finish within {self._max_steps_run} steps"
            )

        if replan.steps != state["steps"]:
            get_stream_writer()(PlanRevised(replan.steps))

        return Command(goto="start_step", update={"steps": replan.steps})

    @staticmethod
    def _progress(goal: str, done: list[StepResult]) -> str:
        """Return the goal and the steps done with what they found, for a prompt.

        Args:
            goal: What the plan must reach.
            done: The steps done, in order.
        """
        steps = "".join(
            f"- {step.description}\n  Result: {step.result}\n" for step in done
        )
        return f"Goal: {goal}\n\nSteps done:\n{steps or '(none)'}\n"

    def run(self, request: str) -> str | PlanReview | ApprovalRequest | None:
        """Plan a request and pause for the user's approval.

        Each plan runs in a new thread of the runner's graph.

        Args:
            request: What the user wants done.

        Returns:
            The plan to approve.
        """
        return self._outcome(self.run_stream(request))

    def approve_plan(self, approved: bool) -> str | PlanReview | ApprovalRequest | None:
        """Answer the plan review: run the plan, or drop it.

        Args:
            approved: Whether the user approves the plan.

        Returns:
            The final answer, a tool call to approve if a step
            pauses, or None if the user drops the plan.
        """
        return self._outcome(self.approve_plan_stream(approved))

    def run_stream(self, request: str) -> Generator[PlanEvent]:
        """Plan a request, and yield the events until the plan waits for approval.

        Each plan runs in a new thread of the runner's graph.

        Args:
            request: What the user wants done.

        Yields:
            The events of the planning, then the PlanReview to answer.
        """
        self._config = {"configurable": {"thread_id": str(uuid4())}}
        yield from self._stream({"request": request})

    def approve_plan_stream(self, approved: bool) -> Generator[PlanEvent]:
        """Answer the plan review, and yield the plan's progress as it comes.

        Args:
            approved: Whether the user approves the plan.

        Yields:
            Each step as it starts and once it is done, with the model calls
            and tool calls of the agent inside it, then the final answer or
            the ApprovalRequest of a paused step. Nothing if the user drops
            the plan.
        """
        yield from self._stream(Command(resume=approved))

    def resume_stream(self, approved: Collection[str]) -> Generator[PlanEvent]:
        """Go on with a step paused by an ApprovalRequest, and yield the events.

        The step goes on where it stopped: it is not shown as starting again.

        Args:
            approved: The ids of the calls the user approved.

        Yields:
            The rest of the plan's events, then the final answer or the next
            ApprovalRequest.
        """
        yield from self._stream(Command(resume=list(approved)))

    def _stream(self, graph_input: _PlanInput | Command[Any]) -> Generator[PlanEvent]:
        """Run the plan's graph and yield its events as they come.

        Args:
            graph_input: The request that starts a plan, or the Command that
                resumes a paused one.

        Yields:
            The events of the plan and of the agent in its steps, with every
            model call, those of the plan and the replans included, then how
            the run ended: a PlanReview, an ApprovalRequest or the Reply.
        """
        numbers = count(start=1)
        reply: AIMessageChunk | None = None
        for part in self._graph.stream(
            graph_input,
            self._config,
            stream_mode=["custom", "updates", "messages"],
            subgraphs=True,
            version="v2",
        ):
            if part["type"] == "custom":
                yield part["data"]
            elif part["type"] == "updates":
                # The steps' updates come from the agent's graph, whose
                # nodes the agent knows how to trace.
                yield from self._agent.trace(part["data"], numbers)
            elif part["type"] == "messages" and not part["ns"]:
                # The plan's own nodes call the model through extract: they
                # have no update to trace, so their calls are counted from
                # the pieces of each reply.
                chunk, _ = part["data"]
                if not isinstance(chunk, AIMessageChunk):
                    continue
                reply = chunk if reply is None else reply + chunk
                if chunk.chunk_position == "last":
                    usage: dict[str, Any] = dict(reply.usage_metadata or {})
                    yield ModelCalled(
                        number=next(numbers),
                        input_tokens=usage.get("input_tokens", 0),
                        output_tokens=usage.get("output_tokens", 0),
                    )
                    reply = None
        snapshot = self._graph.get_state(self._config)
        if snapshot.interrupts:
            value = snapshot.interrupts[0].value
            if isinstance(value, Plan):
                yield PlanReview(plan=value)
            else:
                yield ApprovalRequest(calls=value)
            return
        answer = snapshot.values.get("answer")
        if answer:
            yield Reply(answer)

    def resume(
        self, approved: Collection[str]
    ) -> str | PlanReview | ApprovalRequest | None:
        """Go on with a step paused by an `ApprovalRequest`.

        The step goes on where it stopped: the model that asked for the tool
        is not called again.

        Args:
            approved: The ids of the calls the user approved.

        Returns:
            The final answer, or the next tool call to approve.
        """
        return self._outcome(self.resume_stream(approved))

    @staticmethod
    def _outcome(
        events: Iterable[PlanEvent],
    ) -> str | PlanReview | ApprovalRequest | None:
        """Read a plan's events to the end and return how the run ended.

        Args:
            events: The events of a run of the plan's graph.

        Returns:
            The plan to approve, a tool call to approve, the text of the final
            answer, or None if the user dropped the plan.
        """
        outcome: PlanReview | ApprovalRequest | Reply | None = None
        for event in events:
            if isinstance(event, PlanReview | ApprovalRequest | Reply):
                outcome = event
        return outcome.text if isinstance(outcome, Reply) else outcome
