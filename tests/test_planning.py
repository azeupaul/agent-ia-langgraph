import pytest
from pydantic import ValidationError

from agent_ia_langgraph.planning import MAX_STEPS, Plan, Replan, Step


@pytest.fixture
def plan() -> Plan:
    return Plan(
        goal="Know how long is left before midnight in Tokyo",
        steps=[
            Step(description="Get the current time in Tokyo"),
            Step(description="Compute the time left before midnight"),
        ],
    )


def test_lines_number_the_steps(plan: Plan) -> None:
    assert plan.lines() == [
        "1. Get the current time in Tokyo",
        "2. Compute the time left before midnight",
    ]


@pytest.mark.parametrize(
    "steps",
    [[], [{"description": "Step"}] * (MAX_STEPS + 1), [{"description": ""}]],
    ids=["no-step", "too-many-steps", "empty-step"],
)
def test_rejects_an_invalid_plan(steps: list[dict[str, str]]) -> None:
    with pytest.raises(ValidationError):
        Plan.model_validate({"goal": "Do something", "steps": steps})


def test_the_schema_limits_the_number_of_steps() -> None:
    steps = Plan.model_json_schema()["properties"]["steps"]

    assert steps["minItems"] == 1
    assert steps["maxItems"] == MAX_STEPS


def test_a_replan_gives_either_the_answer_or_the_steps_left() -> None:
    done = Replan(answer="It is 23:10 in Tokyo: 50 minutes are left.")
    going_on = Replan(steps=[Step(description="Compute the time left")])

    assert done.steps == []
    assert going_on.answer is None


@pytest.mark.parametrize(
    "replan",
    [
        {},
        {"answer": "", "steps": []},
        {"answer": "Done.", "steps": [{"description": "One more step"}]},
        {"steps": [{"description": "Step"}] * (MAX_STEPS + 1)},
    ],
    ids=["nothing", "empty-answer", "answer-and-steps", "too-many-steps"],
)
def test_rejects_an_invalid_replan(replan: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Replan.model_validate(replan)
