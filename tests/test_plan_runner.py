import pytest
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.tools import tool

from agent_ia_langgraph.agent import (
    Agent,
    ApprovalRequest,
    ModelCalled,
    Reply,
    ToolDone,
    ToolRequested,
)
from agent_ia_langgraph.planning import (
    Plan,
    PlanError,
    PlanReview,
    PlanRevised,
    PlanRunner,
    Replan,
    Step,
    StepResult,
    StepStarted,
)
from tests.fakes import RecordingChatModel


@tool
def get_time(city: str) -> str:
    """Get the current time in a city."""
    return f"23:10 in {city}"


TOKYO_PLAN = Plan(
    goal="Know the time in Tokyo",
    steps=[Step(description="Get the time in Tokyo")],
)


def test_run_proposes_a_plan_and_waits_for_approval() -> None:
    model = RecordingChatModel(messages=iter([TOKYO_PLAN.model_dump_json()]))
    runner = PlanRunner(Agent(model, tools=[get_time]))

    result = runner.run("What time is it in Tokyo?")

    assert result == PlanReview(plan=TOKYO_PLAN)
    assert len(model.received) == 1  # the plan only: no step has run
    # The planner knows the request and the tools it can plan with.
    request = model.received[0][-1].text
    assert "What time is it in Tokyo?" in request
    assert "get_time: Get the current time in a city." in request


def ask_for_time(city: str, call_id: str) -> AIMessage:
    """A model reply that asks for get_time, as Gemini would."""
    call = ToolCall(name="get_time", args={"city": city}, id=call_id)
    return AIMessage(content="", tool_calls=[call])


def go_on(*descriptions: str) -> str:
    """A replan, as JSON, that goes on with these steps."""
    return Replan(steps=[Step(description=d) for d in descriptions]).model_dump_json()


def answer(text: str) -> str:
    """A replan, as JSON, that gives the final answer."""
    return Replan(answer=text).model_dump_json()


MIDNIGHT_PLAN = Plan(
    goal="Know how long is left before midnight in Tokyo",
    steps=[
        Step(description="Get the time in Tokyo"),
        Step(description="Compute the time left before midnight"),
    ],
)


def test_an_approved_plan_runs_its_steps_in_order() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                MIDNIGHT_PLAN.model_dump_json(),
                ask_for_time("Tokyo", "call_1"),  # step 1
                "It is 23:10 in Tokyo.",
                go_on("Compute the time left before midnight"),  # replan
                "50 minutes are left.",  # step 2
                answer("50 minutes are left before midnight in Tokyo."),
            ]
        )
    )
    agent = Agent(model, tools=[get_time])
    runner = PlanRunner(agent)
    runner.run("How long before midnight in Tokyo?")

    result = runner.approve_plan(True)

    assert result == "50 minutes are left before midnight in Tokyo."
    # Step 1 ran its tool through the agent's graph.
    assert model.received[2][-1].text == "23:10 in Tokyo"
    # Step 2 starts from scratch: its prompt carries the goal and what the
    # steps done found.
    assert len(model.received[4]) == 1  # no message of step 1
    step_two = model.received[4][-1].text
    assert "Know how long is left before midnight in Tokyo" in step_two
    assert "Get the time in Tokyo" in step_two
    assert "It is 23:10 in Tokyo." in step_two
    assert "Compute the time left before midnight" in step_two
    # Only the request and the answer enter the chat's conversation, not the
    # prompts of the steps.
    assert [(message.type, message.text) for message in agent.history] == [
        ("human", "How long before midnight in Tokyo?"),
        ("ai", "50 minutes are left before midnight in Tokyo."),
    ]


def test_a_declined_plan_runs_nothing() -> None:
    model = RecordingChatModel(messages=iter([MIDNIGHT_PLAN.model_dump_json()]))
    agent = Agent(model, tools=[get_time])
    runner = PlanRunner(agent)
    runner.run("How long before midnight in Tokyo?")

    result = runner.approve_plan(False)

    assert result is None
    assert len(model.received) == 1  # the plan only
    assert agent.history == []


def test_a_step_waits_for_the_approval_of_its_tool_calls() -> None:
    saved: list[str] = []

    @tool
    def save_note(title: str) -> str:
        """Save a note."""
        saved.append(title)
        return f"Saved {title}"

    plan = Plan(goal="Keep a note", steps=[Step(description="Save the note")])
    call = ToolCall(name="save_note", args={"title": "Meeting"}, id="call_1")
    model = RecordingChatModel(
        messages=iter(
            [
                plan.model_dump_json(),
                AIMessage(content="", tool_calls=[call]),  # the step asks
                "The note is saved.",
                answer("Your note is saved."),
            ]
        )
    )
    agent = Agent(model, tools=[save_note], confirm_tools={"save_note"})
    runner = PlanRunner(agent)
    runner.run("Save a note about the meeting.")

    request = runner.approve_plan(True)

    assert request == ApprovalRequest(calls=[{**call, "type": "tool_call"}])
    assert saved == []

    result = runner.resume({"call_1"})

    assert result == "Your note is saved."
    assert saved == ["Meeting"]
    # On resume, the step goes on where it stopped: the model that asked for
    # the tool is not called again.
    assert len(model.received) == 4  # plan, step asking, step answer, replan


def test_what_a_step_finds_can_change_the_rest_of_the_plan() -> None:
    plan = Plan(
        goal="Plan an outing in Douala",
        steps=[
            Step(description="Check the weather in Douala"),
            Step(description="Find a park to visit"),
        ],
    )
    model = RecordingChatModel(
        messages=iter(
            [
                plan.model_dump_json(),
                "It rains all day in Douala.",  # step 1
                go_on("Find a museum to visit"),  # the park makes no sense now
                "The maritime museum is open.",  # the revised step 2
                answer("Visit the maritime museum: it rains all day."),
            ]
        )
    )
    runner = PlanRunner(Agent(model))
    runner.run("Plan an outing in Douala today.")

    result = runner.approve_plan(True)

    assert result == "Visit the maritime museum: it rains all day."
    # The replanner saw what step 1 found, and the steps it planned.
    replan_request = model.received[2][-1].text
    assert "It rains all day in Douala." in replan_request
    assert "Find a park to visit" in replan_request
    # The revised step ran instead of the planned one.
    assert "Find a museum to visit" in model.received[3][-1].text


def test_a_plan_that_never_ends_stops_after_max_steps_run() -> None:
    plan = Plan(goal="Never finish", steps=[Step(description="Step 1")])
    model = RecordingChatModel(
        messages=iter(
            [
                plan.model_dump_json(),
                "Done 1.",
                go_on("Step 2"),
                "Done 2.",
                go_on("Step 3"),  # past the budget: the plan must stop here
                "Done 3.",
                answer("Too late."),
            ]
        )
    )
    agent = Agent(model)
    runner = PlanRunner(agent, max_steps_run=2)
    runner.run("Do something that never ends.")

    with pytest.raises(PlanError, match="within 2 steps"):
        runner.approve_plan(True)

    assert len(model.received) == 5  # the plan, then 2 steps and their replans
    # A plan without an answer leaves nothing in the chat's conversation, not
    # even the request.
    assert agent.history == []


def test_the_stream_shows_each_step_then_the_answer() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                MIDNIGHT_PLAN.model_dump_json(),
                ask_for_time("Tokyo", "call_1"),  # step 1
                "It is 23:10 in Tokyo.",
                go_on("Compute the time left before midnight"),  # as planned
                "50 minutes are left.",  # step 2
                answer("50 minutes are left before midnight in Tokyo."),
            ]
        )
    )
    runner = PlanRunner(Agent(model, tools=[get_time]))
    runner.run("How long before midnight in Tokyo?")

    events = list(runner.approve_plan_stream(True))

    # The replan kept the step it had planned: the plan is not revised.
    assert not any(isinstance(event, PlanRevised) for event in events)
    progress = [
        event for event in events if isinstance(event, (StepStarted, StepResult, Reply))
    ]
    assert progress == [
        StepStarted(number=1, description="Get the time in Tokyo"),
        StepResult(description="Get the time in Tokyo", result="It is 23:10 in Tokyo."),
        StepStarted(number=2, description="Compute the time left before midnight"),
        StepResult(
            description="Compute the time left before midnight",
            result="50 minutes are left.",
        ),
        Reply(text="50 minutes are left before midnight in Tokyo."),
    ]


def test_the_stream_shows_the_tool_calls_of_a_step() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                TOKYO_PLAN.model_dump_json(),
                ask_for_time("Tokyo", "call_1"),
                "It is 23:10 in Tokyo.",
                answer("It is 23:10 in Tokyo."),
            ]
        )
    )
    runner = PlanRunner(Agent(model, tools=[get_time]))
    runner.run("What time is it in Tokyo?")

    events = list(runner.approve_plan_stream(True))

    progress = [
        event
        for event in events
        if isinstance(event, (StepStarted, StepResult, ToolRequested, ToolDone))
    ]
    # The step's tool calls come from the agent's graph, inside the step.
    assert progress == [
        StepStarted(number=1, description="Get the time in Tokyo"),
        ToolRequested(name="get_time", args={"city": "Tokyo"}),
        ToolDone(name="get_time", result="23:10 in Tokyo", failed=False),
        StepResult(description="Get the time in Tokyo", result="It is 23:10 in Tokyo."),
    ]


def test_the_stream_pauses_for_the_plan_and_the_tool_calls() -> None:
    call = ToolCall(name="get_time", args={"city": "Tokyo"}, id="call_1")
    model = RecordingChatModel(
        messages=iter(
            [
                TOKYO_PLAN.model_dump_json(),
                AIMessage(content="", tool_calls=[call]),
                "It is 23:10 in Tokyo.",
                answer("It is 23:10 in Tokyo."),
            ]
        )
    )
    runner = PlanRunner(Agent(model, tools=[get_time], confirm_tools={"get_time"}))

    planned = list(runner.run_stream("How long before midnight in Tokyo?"))
    paused = list(runner.approve_plan_stream(True))
    resumed = list(runner.resume_stream({"call_1"}))

    assert planned[-1] == PlanReview(plan=TOKYO_PLAN)
    assert paused[-1] == ApprovalRequest(calls=[{**call, "type": "tool_call"}])
    # The step goes on where it stopped: although LangGraph runs the step's
    # node again, it is not shown as starting twice.
    assert [event for event in resumed if not isinstance(event, ModelCalled)] == [
        ToolDone(name="get_time", result="23:10 in Tokyo", failed=False),
        StepResult(description="Get the time in Tokyo", result="It is 23:10 in Tokyo."),
        Reply(text="It is 23:10 in Tokyo."),
    ]


def test_the_stream_shows_a_revised_plan() -> None:
    plan = Plan(
        goal="Plan an outing in Douala",
        steps=[
            Step(description="Check the weather in Douala"),
            Step(description="Find a park to visit"),
        ],
    )
    model = RecordingChatModel(
        messages=iter(
            [
                plan.model_dump_json(),
                "It rains all day in Douala.",
                go_on("Find a museum to visit"),
                "The maritime museum is open.",
                answer("Visit the maritime museum: it rains all day."),
            ]
        )
    )
    runner = PlanRunner(Agent(model))
    runner.run("Plan an outing in Douala today.")

    events = list(runner.approve_plan_stream(True))

    progress = [
        event for event in events if isinstance(event, (StepStarted, PlanRevised))
    ]
    assert progress == [
        StepStarted(number=1, description="Check the weather in Douala"),
        PlanRevised(steps=[Step(description="Find a museum to visit")]),
        StepStarted(number=2, description="Find a museum to visit"),
    ]


def costing(text: str, input_tokens: int, output_tokens: int) -> AIMessage:
    """A model reply with what it cost in tokens, as Gemini reports it."""
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def test_the_stream_counts_the_model_calls_of_the_plan_and_the_replans() -> None:
    model = RecordingChatModel(
        messages=iter(
            [
                costing(MIDNIGHT_PLAN.model_dump_json(), 100, 10),
                costing("It is 23:10 in Tokyo.", 200, 20),  # step 1
                costing(go_on("Compute the time left before midnight"), 300, 30),
                costing("50 minutes are left.", 400, 40),  # step 2
                costing(answer("50 minutes are left before midnight."), 500, 50),
            ]
        )
    )
    runner = PlanRunner(Agent(model))

    planned = list(runner.run_stream("How long before midnight in Tokyo?"))
    ran = list(runner.approve_plan_stream(True))

    # The plan and the replans are model calls too: the trace shows the whole
    # cost of a plan, not only that of its steps.
    assert [event for event in planned if isinstance(event, ModelCalled)] == [
        ModelCalled(number=1, input_tokens=100, output_tokens=10),
    ]
    assert [event for event in ran if isinstance(event, ModelCalled)] == [
        ModelCalled(number=1, input_tokens=200, output_tokens=20),
        ModelCalled(number=2, input_tokens=300, output_tokens=30),
        ModelCalled(number=3, input_tokens=400, output_tokens=40),
        ModelCalled(number=4, input_tokens=500, output_tokens=50),
    ]
