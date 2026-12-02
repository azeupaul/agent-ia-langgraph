"""Planning: a request split into steps, revised after each step."""

from typing import Self

from pydantic import BaseModel, Field, model_validator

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
