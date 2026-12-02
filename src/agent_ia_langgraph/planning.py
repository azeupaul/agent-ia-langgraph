"""Planning: a request split into steps, revised after each step."""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal, Self, TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, model_validator

from agent_ia_langgraph.agent import Agent, ApprovalRequest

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
        description="The final answer to the goal, for the user, if the steps "
        "done so far are enough. Null if steps are left.",
    )
    steps: list[Step] = Field(
        default_factory=list,
        max_length=MAX_STEPS,
        description="The steps still to do, revised from what the steps done "
        "so far found. Empty when the answer is given.",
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


@dataclass(frozen=True)
class PlanReview:
    """A plan that waits for the user's approval before any step runs."""

    plan: Plan


class _PlanInput(TypedDict):
    """What starts a plan: the user's request."""

    request: str


class _PlanState(_PlanInput):
    """The state of a plan's graph: the request, its plan and the results."""

    plan: Plan
    results: list[str]
    """The final message of each step done, in order."""


class PlanRunner:
    """Plans a request, has the plan approved, then runs it step by step.

    The plan and the progress live in the state of a graph of their own,
    saved by a checkpointer, so a plan can pause for the user's approval.
    """

    def __init__(self, agent: Agent) -> None:
        """Create a runner that plans and runs with an agent.

        Args:
            agent: The agent whose model plans and whose graph runs the steps,
                with its tools and approvals.
        """
        self._agent = agent
        self._config: RunnableConfig = {}
        self._executor = agent.as_subgraph()
        builder = StateGraph(_PlanState, input_schema=_PlanInput)
        builder.add_node("plan", self._plan)
        builder.add_node("review_plan", self._review_plan)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "review_plan")
        builder.add_node("execute_step", self._execute_step)
        builder.add_conditional_edges("execute_step", self._next)
        self._graph = builder.compile(checkpointer=InMemorySaver())

    def _plan(self, state: _PlanState) -> dict[str, Any]:
        """Graph node: ask the model for a plan of the request.

        The model sees the conversation and the tools, but cannot call them.
        """
        tools = self._agent.tool_descriptions or "(none)"
        request = f"Available tools:\n{tools}\n\nRequest to plan: {state['request']}"
        plan = self._agent.extract(request, Plan, instructions=PLAN_INSTRUCTION)
        return {"plan": plan}

    def _review_plan(
        self, state: _PlanState
    ) -> Command[Literal["execute_step", "__end__"]]:
        """Graph node: pause until the user approves the plan, then go on or stop.

        Returns:
            Where to go next: the first step if the user approves the plan,
            the end of the graph otherwise.
        """
        if interrupt(state["plan"]):
            return Command(goto="execute_step")
        return Command(goto="__end__")

    def _execute_step(self, state: _PlanState) -> dict[str, Any]:
        """Graph node: run the next step with the agent's graph.

        The step starts from scratch, so its prompt carries the goal, the plan
        and the results of the steps done. Nothing changes before the agent's
        graph runs: if a tool call in it waits for approval, LangGraph runs
        this node again on resume, and the agent's graph goes on where it
        stopped.

        Returns:
            The update to merge into the state: the results with the new one.
        """
        results = state.get("results", [])
        prompt = self._step_prompt(state["plan"], results)
        output = self._executor.invoke({"messages": [HumanMessage(prompt)]})
        return {"results": [*results, output["messages"][-1].text]}

    @staticmethod
    def _step_prompt(plan: Plan, results: list[str]) -> str:
        """Return the message that asks for the next step of the plan.

        Args:
            plan: The plan being run.
            results: The results of the steps done, in order.
        """
        steps = "\n".join(plan.lines())
        done = "".join(
            f"Result of step {number}: {result}\n"
            for number, result in enumerate(results, start=1)
        )
        number = len(results) + 1
        return (
            f"We are following this plan to reach the goal: {plan.goal}\n"
            f"{steps}\n\n{done}\n"
            f"Do step {number} now, and only this step: "
            f"{plan.steps[number - 1].description}"
        )

    @staticmethod
    def _next(state: _PlanState) -> str:
        """Conditional edge: go on with the next step, or end once all ran."""
        if len(state["results"]) < len(state["plan"].steps):
            return "execute_step"
        return END

    def run(self, request: str) -> str | PlanReview | ApprovalRequest | None:
        """Plan a request and pause for the user's approval.

        Each plan runs in a new thread of the runner's graph.

        Args:
            request: What the user wants done.

        Returns:
            The plan to approve.
        """
        self._config = {"configurable": {"thread_id": str(uuid4())}}
        return self._outcome(self._graph.invoke({"request": request}, self._config))

    def approve_plan(self, approved: bool) -> str | PlanReview | ApprovalRequest | None:
        """Answer the plan review: run the plan, or drop it.

        Args:
            approved: Whether the user approves the plan.

        Returns:
            The result of the last step, a tool call to approve if a step
            pauses, or None if the user drops the plan.
        """
        result = self._graph.invoke(Command(resume=approved), self._config)
        return self._outcome(result)

    def resume(
        self, approved: Collection[str]
    ) -> str | PlanReview | ApprovalRequest | None:
        """Go on with a step paused by an `ApprovalRequest`.

        The step goes on where it stopped: the model that asked for the tool
        is not called again.

        Args:
            approved: The ids of the calls the user approved.

        Returns:
            The result of the last step, or the next tool call to approve.
        """
        result = self._graph.invoke(Command(resume=list(approved)), self._config)
        return self._outcome(result)

    @staticmethod
    def _outcome(
        result: dict[str, Any],
    ) -> str | PlanReview | ApprovalRequest | None:
        """Turn the graph's output into what the caller needs next.

        Args:
            result: What the plan's graph returned, paused or ended.

        Returns:
            The plan to approve, a tool call to approve, the result of the last
            step, or None if the plan was dropped.
        """
        if "__interrupt__" in result:
            value = result["__interrupt__"][0].value
            if isinstance(value, Plan):
                return PlanReview(plan=value)
            return ApprovalRequest(calls=value)
        results = result.get("results")
        return str(results[-1]) if results else None
