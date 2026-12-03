"""Evaluation: run cases with the real agent and record what it did."""

import tomllib
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any, Literal, Self

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_ia_langgraph.agent import (
    DEFAULT_SYSTEM_PROMPT,
    Agent,
    ApprovalRequest,
    Event,
    ModelCalled,
    Reply,
    ToolRequested,
)
from agent_ia_langgraph.planning import PlanEvent, PlanReview, PlanRunner
from agent_ia_langgraph.tools import TOOLS_TO_CONFIRM, build_tools


def _format_call(name: str, args: dict[str, Any]) -> str:
    """Return a tool call as the report shows it, such as f(x='a')."""
    arguments = ", ".join(f"{key}={value!r}" for key, value in args.items())
    return f"{name}({arguments})"


class ExpectedCall(BaseModel):
    """A tool call the agent should make, with the arguments that matter."""

    model_config = ConfigDict(extra="forbid")

    name: str
    """The name of the tool, such as "get_current_time"."""
    args: dict[str, Any] = {}
    """The arguments that must have these values. The others are free."""

    def label(self) -> str:
        """Return the call as the report shows it, such as calls f(x='a')."""
        return f"calls {_format_call(self.name, self.args)}"

    def found_in(self, tool_calls: list[ToolRequested]) -> bool:
        """Return whether one of the calls matches this one.

        A call matches when it has the same name and, at least, the expected
        arguments with their values. Extra arguments and extra calls are not
        faults, and the order does not matter.

        Args:
            tool_calls: The trajectory of a run.
        """
        return any(
            call.name == self.name
            and all(
                key in call.args and call.args[key] == value
                for key, value in self.args.items()
            )
            for call in tool_calls
        )


class Case(BaseModel):
    """A request to run with the agent, and how to grade what it does."""

    model_config = ConfigDict(extra="forbid")
    name: str
    """A short id, unique in the cases file, shown in the report."""
    kind: Literal["chat", "plan"]
    """Whether the request is sent as a chat turn or as a /plan."""
    request: str
    """What the user asks, word for word."""
    expected_in_answer: list[str | list[str]] = []
    """Texts the answer must contain, exactly, such as "23:10". A list among
    them accepts any one of its forms, such as ["23:10", "23h10"]."""
    expected_calls: list[ExpectedCall] = []
    """Tool calls the agent should make, in any order."""
    max_steps: int | None = None
    """The most steps the plan may have, for a plan case. None: no limit."""

    @model_validator(mode="after")
    def _max_steps_of_a_plan(self) -> Self:
        """Check that max_steps is only set on a plan case."""
        if self.max_steps is not None and self.kind != "plan":
            raise ValueError("max_steps only applies to a plan case")
        return self


class _CasesFile(BaseModel):
    """The cases file: a list of [[case]] tables."""

    case: list[Case]

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        """Check that each case has its own name, as the report shows them."""
        names = [case.name for case in self.case]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"each case needs its own name: {', '.join(duplicates)}")
        return self


def load_cases(path: Path) -> list[Case]:
    """Read the cases of an evaluation from a TOML file.

    Args:
        path: The cases file, with one [[case]] table per case.

    Returns:
        The cases, in the order of the file.

    Raises:
        tomllib.TOMLDecodeError: If the file is not valid TOML.
        pydantic.ValidationError: If a case is incomplete or invalid, has a
            field the cases do not know, shares its name with another, or
            sets max_steps without being a plan case.
    """
    with path.open("rb") as file:
        return _CasesFile.model_validate(tomllib.load(file)).case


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
    plan: list[str] = field(default_factory=list)
    """The steps of the plan as proposed, before any revision. Empty for a chat case."""


class _Recorder:
    """Reads the events of a run and keeps what the grading needs."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self._answer = ""
        self._tool_calls: list[ToolRequested] = []
        self._model_calls = self._input_tokens = self._output_tokens = 0
        self._plan: list[str] = []

    def read(
        self, events: Iterable[Event | PlanEvent]
    ) -> PlanReview | ApprovalRequest | None:
        """Record the events of a stream, to its end.

        Args:
            events: The events of a chat turn or of a plan, or of their
                resumed part.

        Returns:
            The pause the stream ended on, or None if the run is over.
        """
        pause: PlanReview | ApprovalRequest | None = None
        for event in events:
            if isinstance(event, ToolRequested):
                self._tool_calls.append(event)
            elif isinstance(event, ModelCalled):
                self._model_calls += 1
                self._input_tokens += event.input_tokens
                self._output_tokens += event.output_tokens
            elif isinstance(event, Reply):
                self._answer = event.text
            elif isinstance(event, PlanReview):
                self._plan = [step.description for step in event.plan.steps]
                pause = event
            elif isinstance(event, ApprovalRequest):
                pause = event
        return pause

    def run(self) -> Run:
        """Return what was recorded."""
        return Run(
            self._answer,
            self._tool_calls,
            self._model_calls,
            self._input_tokens,
            self._output_tokens,
            self._plan,
        )


def _approve_all(request: ApprovalRequest) -> set[str]:
    """Return the ids of all the calls of the request: nobody to ask."""
    return {call["id"] for call in request.calls if call["id"] is not None}


def run_case(case: Case, model: BaseChatModel, now: Callable[[], datetime]) -> Run:
    """Run a case once with the real agent, and record what it did.

    The agent has the chat's tools and system prompt. The notes it writes go
    to a temporary folder, deleted after the run. The plan and the tool calls
    that wait for approval are all approved: there is nobody to ask, and the
    evaluation measures what the model does.

    Args:
        case: The case to run, as a chat turn or as a plan.
        model: The chat model that answers: Gemini, or a fake in the tests.
        now: The clock of get_current_time, fixed so that the expected
            answers are known in advance.

    Returns:
        The answer, the tool calls in order, the cost of the run, and the
        plan as proposed for a plan case.
    """
    recorder = _Recorder()
    with TemporaryDirectory() as notes_dir:
        agent = Agent(
            model,
            tools=build_tools(Path(notes_dir), now),
            confirm_tools=TOOLS_TO_CONFIRM,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
        )
        if case.kind == "plan":
            runner = PlanRunner(agent)
            events: Iterable[Event | PlanEvent] = runner.run_stream(case.request)
            while (pause := recorder.read(events)) is not None:
                if isinstance(pause, PlanReview):
                    events = runner.approve_plan_stream(True)
                else:
                    events = runner.resume_stream(_approve_all(pause))
        else:
            events = agent.chat_stream(case.request)
            while (pause := recorder.read(events)) is not None:
                # A chat turn only pauses for its tool calls.
                assert isinstance(pause, ApprovalRequest)
                events = agent.resume_stream(_approve_all(pause))
    return recorder.run()


@dataclass(frozen=True)
class Check:
    """One thing the grading checked on a run, and whether it held."""

    name: str
    """What was checked, as the report shows it."""
    passed: bool
    detail: str = ""
    """What explains a failure, such as the answer given. Empty on success."""


def _contains(expected: str | list[str], answer: str) -> Check:
    """Check that the answer contains the text, or one of its forms.

    Args:
        expected: A text, or a list of forms of which any one is enough.
        answer: The answer of the run.
    """
    forms = [expected] if isinstance(expected, str) else expected
    name = "answer contains " + " or ".join(repr(form) for form in forms)
    if any(form in answer for form in forms):
        return Check(name, passed=True)
    return Check(name, passed=False, detail=f"answer: {answer!r}")


def grade(case: Case, run: Run) -> list[Check]:
    """Check a run against what its case expects, with code only.

    Args:
        case: The case, with what it expects.
        run: What the agent did on one run of the case.

    Returns:
        One check per expectation of the case, in a stable order.
    """
    answer = [_contains(text, run.answer) for text in case.expected_in_answer]
    made = ", ".join(_format_call(c.name, c.args) for c in run.tool_calls)
    calls = [
        Check(name=call.label(), passed=True)
        if call.found_in(run.tool_calls)
        else Check(name=call.label(), passed=False, detail=f"calls: {made or 'none'}")
        for call in case.expected_calls
    ]
    checks = answer + calls
    if case.max_steps is not None:
        name = f"plan has at most {case.max_steps} step(s)"
        if len(run.plan) <= case.max_steps:
            checks.append(Check(name, passed=True))
        else:
            steps = "; ".join(f"{n}. {step}" for n, step in enumerate(run.plan, 1))
            checks.append(Check(name, passed=False, detail=f"plan: {steps}"))
    return checks


@dataclass(frozen=True)
class CheckRate:
    """How often a check held over the runs of a case."""

    name: str
    passed: int
    """The number of runs on which the check held."""
    failures: list[str] = field(default_factory=list)
    """What explains each failure, with the run it happened on."""


@dataclass(frozen=True)
class CaseSummary:
    """The results of a case over several runs, for the report."""

    name: str
    runs: int
    """The number of runs of the case."""
    checks: list[CheckRate]
    """The checks of the case, in the order of grade."""
    mean_model_calls: float
    """The mean number of model calls of a run."""
    mean_input_tokens: float
    mean_output_tokens: float
    errors: list[str] = field(default_factory=list)
    """The runs that raised an error, such as an API outage, with the error."""

    def to_markdown(self) -> str:
        """Return the section of the case in the report.

        The section has the table of the checks, what explains their failures
        if any, the runs that raised an error, and the mean cost of a run.
        Without a run that ended, it only lists the errors.
        """
        errors = "".join(f"- {error}\n" for error in self.errors)
        if self.runs == 0:
            # Without a run that ended, a cost of 0 would mislead.
            return (
                f"## {self.name}\n\nNo run ended: see the errors.\n\n"
                f"Errors:\n\n{errors}"
            )
        if errors:
            errors = f"Errors:\n\n{errors}\n"
        rows = "".join(
            f"| {check.name} | {check.passed}/{self.runs} |\n" for check in self.checks
        )
        failures = "".join(
            f"- {check.name}, {failure}\n"
            for check in self.checks
            for failure in check.failures
        )
        if failures:
            failures = f"Failures:\n\n{failures}\n"
        return (
            f"## {self.name}\n\n"
            "| Check | Passed |\n|---|---|\n"
            f"{rows}\n"
            f"{failures}"
            f"{errors}"
            f"Mean cost of a run: {self.mean_model_calls:.1f} model calls, "
            f"{self.mean_input_tokens:.0f} tokens in, "
            f"{self.mean_output_tokens:.0f} out.\n"
        )


@dataclass(frozen=True)
class Graded:
    """A run with its checks, from the code and from the judge."""

    number: int
    """The number of the run, from 1, as the report shows it."""
    run: Run
    checks: list[Check]
    """The checks of the run, in the same order for every run of a case."""


def summarize(
    name: str, graded: list[Graded], errors: Sequence[str] = ()
) -> CaseSummary:
    """Count how often each check held over the runs of a case.

    Args:
        name: The name of the case.
        graded: The runs of the case, each with its checks.
        errors: The runs that raised an error, kept apart from the rates.

    Returns:
        The number of runs, for each check the number of runs it held on,
        and the mean cost of a run.
    """
    if not graded:
        # Every run raised: nothing to count, but the report must go on.
        return CaseSummary(name, 0, [], 0, 0, 0, list(errors))
    runs = [one.run for one in graded]
    # One row of checks per run; zip turns them into one column per check.
    columns = zip(*(one.checks for one in graded), strict=True)
    return CaseSummary(
        name=name,
        runs=len(graded),
        checks=[
            CheckRate(
                name=column[0].name,
                passed=sum(c.passed for c in column),
                failures=[
                    f"run {one.number}: {check.detail}"
                    for one, check in zip(graded, column, strict=True)
                    if not check.passed
                ],
            )
            for column in columns
        ],
        mean_model_calls=fmean(run.model_calls for run in runs),
        mean_input_tokens=fmean(run.input_tokens for run in runs),
        mean_output_tokens=fmean(run.output_tokens for run in runs),
        errors=list(errors),
    )


@dataclass(frozen=True)
class Report:
    """The results of an evaluation, dated, with the model that answered."""

    day: date
    """The day the evaluation ran."""
    model: str
    """The chat model that answered, such as "gemini-3.5-flash-lite"."""
    cases: list[CaseSummary]

    def to_markdown(self) -> str:
        """Return the report in Markdown, one section per case."""
        header = f"# Evaluation results\n\n{self.day.isoformat()} · {self.model}\n"
        return "\n".join([header, *(case.to_markdown() for case in self.cases)])


JUDGE_INSTRUCTION = (
    "You review the plan an assistant made for a user's request, before it "
    "runs. The assistant runs each step with its tools, then gives the final "
    "answer to the user itself, after the last step. For each step, in order, "
    "say whether the request needs it, and why in one sentence. A step that "
    "uses a tool the request needs is useful: getting the time, computing "
    "with the calculator, which the assistant must use instead of computing "
    "by heart, or writing a note the user asked for. A step is not useful if "
    "it repeats another step, does something the request does not ask for, "
    "or only writes, sums up or presents the final answer to the user."
)
"""The system prompt of the judge of the plans."""


class StepVerdict(BaseModel):
    """The judge's verdict on one step of a plan."""

    useful: bool = Field(description="Whether the answer needs this step.")
    reason: str = Field(description="Why, in one sentence.")


class Verdict(BaseModel):
    """The judge's verdicts on a plan, one per step, in order."""

    steps: list[StepVerdict] = Field(
        description="One verdict per step of the plan, in the order of the plan."
    )


def judge_plan(case: Case, run: Run, judge: BaseChatModel) -> list[Check]:
    """Ask a model whether every step of the plan of a run is useful.

    The judge sees the tools of the assistant, the request and the plan as
    proposed, nothing else: it runs on an agent of its own, without
    conversation, and cannot call the tools.

    Args:
        case: The case, with its request.
        run: The run, with the plan as proposed.
        judge: The chat model that judges.

    Returns:
        One check for the whole plan, with the useless steps and the reasons
        of the judge if it fails, or none for a chat case.
    """
    if case.kind != "plan":
        return []
    # The judge reads the tools the steps can use, but never runs them.
    judge_agent = Agent(judge, tools=build_tools(Path("notes")))
    steps = "".join(f"{number}. {step}\n" for number, step in enumerate(run.plan, 1))
    verdict = judge_agent.extract(
        f"Tools of the assistant:\n{judge_agent.tool_descriptions}\n\n"
        f"Request: {case.request}\n\nPlan:\n{steps}",
        Verdict,
        instructions=JUDGE_INSTRUCTION,
    )
    name = "judge: every step of the plan is useful"
    useless = [
        f"{number}. {step} ({judged.reason})"
        # The verdicts come in the order of the steps. If the judge gives
        # fewer or more of them, the extra steps or verdicts are left out.
        for number, (step, judged) in enumerate(
            zip(run.plan, verdict.steps, strict=False), 1
        )
        if not judged.useful
    ]
    if not useless:
        return [Check(name, passed=True)]
    return [Check(name, passed=False, detail=f"useless: {'; '.join(useless)}")]


def evaluate(
    case: Case, model: BaseChatModel, runs: int, now: Callable[[], datetime]
) -> CaseSummary:
    """Run a case several times, grade each run, and sum up the results.

    The same model answers and judges the plans. A run that raises an error,
    such as an API outage, is not a fault of the agent: it is kept apart, and
    the evaluation goes on.

    Args:
        case: The case to run.
        model: The chat model of the agent and of the judge.
        runs: How many times to run the case.
        now: The clock of get_current_time.

    Returns:
        The pass rate of each check over the runs that ended, the mean cost
        of a run, and the errors.
    """
    graded: list[Graded] = []
    errors: list[str] = []
    for number in range(1, runs + 1):
        print(f"{case.name}: run {number}/{runs}", flush=True)
        try:
            run = run_case(case, model, now)
            checks = grade(case, run) + judge_plan(case, run, model)
        except Exception as error:
            print(f"{case.name}: run {number} raised {error}", flush=True)
            errors.append(f"run {number}: {error}")
            continue
        graded.append(Graded(number, run, checks))
    return summarize(case.name, graded, errors)


class JudgeCase(BaseModel):
    """A plan written by hand, with the verdict of a person, to check the judge."""

    model_config = ConfigDict(extra="forbid")

    name: str
    """A short id, unique in the file, shown in the report."""
    request: str
    """What the user asked."""
    steps: list[str]
    """The plan, as the planner would write it."""
    every_step_useful: bool
    """The verdict of a person: does the request need every step?"""
    why: str = ""
    """Why, for the person who reads the report."""


class _JudgeCasesFile(BaseModel):
    """The file of the plans to check the judge: a list of [[plan]] tables."""

    plan: list[JudgeCase]


def load_judge_cases(path: Path) -> list[JudgeCase]:
    """Read the plans that check the judge from a TOML file.

    Args:
        path: The file, with one [[plan]] table per plan.

    Returns:
        The plans, in the order of the file.

    Raises:
        tomllib.TOMLDecodeError: If the file is not valid TOML.
        pydantic.ValidationError: If a plan is incomplete or has a field the
            plans do not know.
    """
    with path.open("rb") as file:
        return _JudgeCasesFile.model_validate(tomllib.load(file)).plan


@dataclass(frozen=True)
class JudgeAgreement:
    """How often the judge agreed with a person on a plan."""

    name: str
    every_step_useful: bool
    """The verdict of the person."""
    runs: int
    """The number of times the judge judged the plan."""
    agreed: int
    """The number of times it gave the verdict of the person."""
    disagreements: list[str] = field(default_factory=list)
    """What explains each disagreement, with the run it happened on."""


def check_judge(plan: JudgeCase, judge: BaseChatModel, runs: int) -> JudgeAgreement:
    """Have the judge judge a plan written by hand, and compare with a person.

    Args:
        plan: The plan, with the verdict of a person.
        judge: The chat model that judges.
        runs: How many times to judge the plan.

    Returns:
        How often the judge agreed, and what explains each disagreement: the
        reason of the judge when it rejects a useful step, the reason of the
        person when it misses a useless one.
    """
    case = Case(name=plan.name, kind="plan", request=plan.request)
    run = Run(
        answer="",
        tool_calls=[],
        model_calls=0,
        input_tokens=0,
        output_tokens=0,
        plan=plan.steps,
    )
    agreed = 0
    disagreements: list[str] = []
    for number in range(1, runs + 1):
        [check] = judge_plan(case, run, judge)
        if check.passed == plan.every_step_useful:
            agreed += 1
        elif check.passed:
            disagreements.append(
                f"run {number}: the judge found every step useful, while: {plan.why}"
            )
        else:
            disagreements.append(f"run {number}: {check.detail}")
    return JudgeAgreement(
        plan.name, plan.every_step_useful, runs, agreed, disagreements
    )


@dataclass(frozen=True)
class JudgeReport:
    """How often the judge agreed with a person, plan by plan, dated."""

    day: date
    """The day of the check."""
    model: str
    """The chat model that judged."""
    agreements: list[JudgeAgreement]

    def to_markdown(self) -> str:
        """Return the report in Markdown.

        It has a row per plan, the total agreement, and what explains each
        disagreement.
        """
        rows = "".join(
            f"| {one.name} | "
            f"{'every step useful' if one.every_step_useful else 'a useless step'} | "
            f"{one.agreed}/{one.runs} |\n"
            for one in self.agreements
        )
        agreed = sum(one.agreed for one in self.agreements)
        runs = sum(one.runs for one in self.agreements)
        disagreements = "".join(
            f"- {one.name}, {disagreement}\n"
            for one in self.agreements
            for disagreement in one.disagreements
        )
        if disagreements:
            disagreements = f"\nDisagreements:\n\n{disagreements}"
        return (
            f"# Judge check\n\n{self.day.isoformat()} · {self.model}\n\n"
            "| Plan | Person | Agreed |\n|---|---|---|\n"
            f"{rows}\n"
            f"Agreement: {agreed}/{runs}.\n"
            f"{disagreements}"
        )


def select_cases(cases: list[Case], names: Collection[str]) -> list[Case]:
    """Keep only the cases with these names, in the order of the file.

    Args:
        cases: The cases of the file.
        names: The names of the cases to run.

    Returns:
        The named cases, in the order of the file.

    Raises:
        ValueError: If a name matches no case: a typo would run nothing.
    """
    known = [case.name for case in cases]
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(
            f"unknown case: {', '.join(unknown)} (known: {', '.join(known)})"
        )
    return [case for case in cases if case.name in names]
