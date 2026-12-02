from langchain_core.tools import tool

from agent_ia_langgraph.agent import Agent
from agent_ia_langgraph.planning import Plan, PlanReview, PlanRunner, Step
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
