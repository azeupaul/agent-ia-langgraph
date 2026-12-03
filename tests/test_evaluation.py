from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from langchain_core.messages import ToolCall
from pydantic import ValidationError

from agent_ia_langgraph.agent import ToolRequested
from agent_ia_langgraph.evaluation import (
    Case,
    CaseSummary,
    Check,
    CheckRate,
    ExpectedCall,
    Graded,
    JudgeAgreement,
    JudgeCase,
    JudgeReport,
    Report,
    Run,
    StepVerdict,
    Verdict,
    check_judge,
    evaluate,
    grade,
    judge_plan,
    load_cases,
    load_judge_cases,
    run_case,
    select_cases,
    summarize,
)
from agent_ia_langgraph.planning import Plan, Replan, Step
from tests.fakes import RecordingChatModel, costing


def fixed_now() -> datetime:
    """The clock of the evaluation: 23:10 in Tokyo."""
    return datetime(2026, 12, 2, 14, 10, tzinfo=UTC)


def test_a_chat_case_records_the_answer_the_tool_calls_and_the_cost() -> None:
    call = ToolCall(
        name="get_current_time", args={"timezone": "Asia/Tokyo"}, id="call_1"
    )
    model = RecordingChatModel(
        messages=iter(
            [
                costing("", 500, 20, tool_calls=[call]),
                costing("It is 23:10 in Tokyo.", 600, 15),
            ]
        )
    )
    case = Case(name="time-in-tokyo", kind="chat", request="What time is it in Tokyo?")

    run = run_case(case, model, fixed_now)

    # The real agent ran, with the real tools: the run keeps what the grading
    # needs, the answer, the calls the model asked for, and the whole cost.
    assert run == Run(
        answer="It is 23:10 in Tokyo.",
        tool_calls=[
            ToolRequested(name="get_current_time", args={"timezone": "Asia/Tokyo"})
        ],
        model_calls=2,
        input_tokens=1100,
        output_tokens=35,
    )


def test_the_tool_calls_waiting_for_approval_are_approved() -> None:
    call = ToolCall(
        name="write_note",
        args={"title": "Meeting", "content": "Thursday at 10."},
        id="call_1",
    )
    model = RecordingChatModel(
        messages=iter(
            [
                costing("", 500, 20, tool_calls=[call]),
                costing("The note is saved.", 600, 15),
            ]
        )
    )
    case = Case(name="note", kind="chat", request="Note the meeting on Thursday.")

    run = run_case(case, model, fixed_now)

    # An evaluation has nobody to ask: it approves, and the note is written.
    assert model.received[1][-1].text.endswith("Meeting.md")
    assert run == Run(
        answer="The note is saved.",
        tool_calls=[ToolRequested(name="write_note", args=call["args"])],
        model_calls=2,  # counted before and after the approval
        input_tokens=1100,
        output_tokens=35,
    )


def test_a_plan_case_approves_the_plan_and_records_its_steps() -> None:
    plan = Plan(
        goal="Know the time in Tokyo",
        steps=[Step(description="Get the time in Tokyo")],
    )
    call = ToolCall(
        name="get_current_time", args={"timezone": "Asia/Tokyo"}, id="call_1"
    )
    model = RecordingChatModel(
        messages=iter(
            [
                costing(plan.model_dump_json(), 100, 10),
                costing("", 200, 20, tool_calls=[call]),  # the step
                costing("It is 23:10 in Tokyo.", 300, 30),
                costing(Replan(answer="It is 23:10.").model_dump_json(), 400, 40),
            ]
        )
    )
    case = Case(name="plan-tokyo", kind="plan", request="What time is it in Tokyo?")

    run = run_case(case, model, fixed_now)

    # The plan as proposed, before any revision: what the grading of the
    # planner reads. The cost counts the plan and the replans too.
    assert run == Run(
        answer="It is 23:10.",
        tool_calls=[
            ToolRequested(name="get_current_time", args={"timezone": "Asia/Tokyo"})
        ],
        model_calls=4,
        input_tokens=1000,
        output_tokens=100,
        plan=["Get the time in Tokyo"],
    )


def test_the_tools_read_the_clock_of_the_evaluation() -> None:
    call = ToolCall(
        name="get_current_time", args={"timezone": "Asia/Tokyo"}, id="call_1"
    )
    model = RecordingChatModel(
        messages=iter(
            [
                costing("", 500, 20, tool_calls=[call]),
                costing("It is 23:10 in Tokyo.", 600, 15),
            ]
        )
    )
    case = Case(name="time-in-tokyo", kind="chat", request="What time is it in Tokyo?")

    run_case(case, model, fixed_now)

    # The model gets the fixed time: the expected answers can be written once.
    assert model.received[1][-1].text == "2026-12-02T23:10:00+09:00"


def test_the_cases_are_read_from_a_toml_file(tmp_path: Path) -> None:
    cases_file = tmp_path / "cases.toml"
    cases_file.write_text(
        """
[[case]]
name = "time-in-tokyo"
kind = "chat"
request = "What time is it in Tokyo?"

[[case]]
name = "plan-midnight"
kind = "plan"
request = "How long before midnight in Tokyo?"
""",
        encoding="utf-8",
    )

    cases = load_cases(cases_file)

    assert cases == [
        Case(name="time-in-tokyo", kind="chat", request="What time is it in Tokyo?"),
        Case(
            name="plan-midnight",
            kind="plan",
            request="How long before midnight in Tokyo?",
        ),
    ]


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        (
            """
[[case]]
name = "time-in-tokyo"
kind = "chat"
request = "What time is it in Tokyo?"
expected_in_anwser = ["23:10"]
""",
            "expected_in_anwser",
        ),
        (
            """
[[case]]
name = "time-in-tokyo"
kind = "chat"
request = "What time is it in Tokyo?"

[[case]]
name = "time-in-tokyo"
kind = "plan"
request = "What time is it in Tokyo?"
""",
            "time-in-tokyo",
        ),
        (
            """
[[case]]
name = "time-in-tokyo"
kind = "chat"
request = "What time is it in Tokyo?"
max_steps = 1
""",
            "max_steps",
        ),
    ],
    ids=["unknown-field", "duplicate-name", "max-steps-of-a-chat"],
)
def test_a_badly_written_cases_file_is_refused(
    tmp_path: Path, cases: str, message: str
) -> None:
    cases_file = tmp_path / "cases.toml"
    cases_file.write_text(cases, encoding="utf-8")

    # Refused before any token is spent, with the culprit named.
    with pytest.raises(ValidationError, match=message):
        load_cases(cases_file)


def test_the_answer_must_contain_each_expected_text() -> None:
    case = Case(
        name="midnight-in-tokyo",
        kind="chat",
        request="How long before midnight in Tokyo?",
        expected_in_answer=["50 minutes", "Tokyo"],
    )
    run = Run(
        answer="It is 23:10 in Tokyo.",
        tool_calls=[],
        model_calls=1,
        input_tokens=500,
        output_tokens=20,
    )

    checks = grade(case, run)

    # One check per expected text: the report shows which one is missing,
    # and the answer given instead.
    assert checks == [
        Check(
            name="answer contains '50 minutes'",
            passed=False,
            detail="answer: 'It is 23:10 in Tokyo.'",
        ),
        Check(name="answer contains 'Tokyo'", passed=True),
    ]


def test_each_expected_call_must_be_in_the_trajectory() -> None:
    case = Case(
        name="midnight-note",
        kind="chat",
        request="Note how long is left before midnight in Tokyo and in Douala.",
        expected_calls=[
            ExpectedCall(name="get_current_time", args={"timezone": "Asia/Tokyo"}),
            ExpectedCall(name="get_current_time", args={"timezone": "Africa/Douala"}),
            ExpectedCall(name="write_note", args={"title": "Midnight"}),
        ],
    )
    run = Run(
        answer="Noted.",
        tool_calls=[
            ToolRequested(name="get_current_time", args={"timezone": "Asia/Tokyo"}),
            ToolRequested(name="calculate", args={"expression": "24 * 60 - 1390"}),
            ToolRequested(
                name="write_note", args={"title": "Midnight", "content": "50 minutes."}
            ),
        ],
        model_calls=3,
        input_tokens=1500,
        output_tokens=60,
    )

    checks = grade(case, run)

    # An expected call is found with at least its expected arguments, in any
    # order: the content of the note is the model's to write, and an extra
    # call, such as calculate, is not a fault.
    assert checks == [
        Check(name="calls get_current_time(timezone='Asia/Tokyo')", passed=True),
        Check(
            name="calls get_current_time(timezone='Africa/Douala')",
            passed=False,
            detail=(
                "calls: get_current_time(timezone='Asia/Tokyo'), "
                "calculate(expression='24 * 60 - 1390'), "
                "write_note(title='Midnight', content='50 minutes.')"
            ),
        ),
        Check(name="calls write_note(title='Midnight')", passed=True),
    ]


@pytest.mark.parametrize(
    ("plan", "passed", "detail"),
    [
        (["Get the time in Tokyo"], True, ""),
        (
            ["Get the time in Tokyo", "Write the final answer"],
            False,
            "plan: 1. Get the time in Tokyo; 2. Write the final answer",
        ),
    ],
    ids=["short-enough", "one-step-too-many"],
)
def test_a_plan_must_not_have_more_steps_than_needed(
    plan: list[str], passed: bool, detail: str
) -> None:
    case = Case(
        name="plan-tokyo",
        kind="plan",
        request="What time is it in Tokyo?",
        max_steps=1,
    )
    run = Run(
        answer="It is 23:10.",
        tool_calls=[],
        model_calls=4,
        input_tokens=1000,
        output_tokens=100,
        plan=plan,
    )

    checks = grade(case, run)

    # The plan as proposed is graded: a step the replanner drops still cost
    # a call, and shows a planner that pads its plans.
    assert checks == [
        Check(name="plan has at most 1 step(s)", passed=passed, detail=detail)
    ]


def answered(text: str) -> Run:
    """A run that gave this answer, at the same cost as any other."""
    return Run(
        answer=text,
        tool_calls=[],
        model_calls=2,
        input_tokens=1000,
        output_tokens=50,
    )


def test_the_summary_gives_each_check_its_pass_rate() -> None:
    answer = "answer contains '23:10'"
    judge = "judge: every step of the plan is useful"
    graded = [
        Graded(1, answered("23:10"), [Check(answer, True), Check(judge, True)]),
        Graded(
            2,
            answered("11:10 PM"),
            [Check(answer, False, "answer: '11:10 PM'"), Check(judge, True)],
        ),
        Graded(
            3,
            answered("23:10"),
            [Check(answer, True), Check(judge, False, "useless: 2. Write it")],
        ),
    ]

    summary = summarize("plan-tokyo", graded)

    # The model does not answer twice the same: a rate, not a verdict. The
    # checks come from the code and from the judge alike, and each failure
    # keeps its detail, with the run it happened on.
    assert summary == CaseSummary(
        name="plan-tokyo",
        runs=3,
        checks=[
            CheckRate(name=answer, passed=2, failures=["run 2: answer: '11:10 PM'"]),
            CheckRate(name=judge, passed=2, failures=["run 3: useless: 2. Write it"]),
        ],
        mean_model_calls=2,
        mean_input_tokens=1000,
        mean_output_tokens=50,
    )


def test_the_summary_gives_the_mean_cost_of_a_run() -> None:
    graded = [
        Graded(
            1,
            Run(
                answer="",
                tool_calls=[],
                model_calls=2,
                input_tokens=1000,
                output_tokens=40,
            ),
            [],
        ),
        Graded(
            2,
            Run(
                answer="",
                tool_calls=[],
                model_calls=4,
                input_tokens=2000,
                output_tokens=50,
            ),
            [],
        ),
        Graded(
            3,
            Run(
                answer="",
                tool_calls=[],
                model_calls=6,
                input_tokens=3000,
                output_tokens=90,
            ),
            [],
        ),
    ]

    summary = summarize("time-in-tokyo", graded)

    # The cost to compare before and after a change of the prompts.
    assert summary.mean_model_calls == 4
    assert summary.mean_input_tokens == 2000
    assert summary.mean_output_tokens == 60


def test_the_report_is_written_in_markdown() -> None:
    report = Report(
        day=date(2026, 12, 3),
        model="gemini-3.5-flash-lite",
        cases=[
            CaseSummary(
                name="time-in-tokyo",
                runs=5,
                checks=[
                    CheckRate(name="answer contains '23:10'", passed=5),
                    CheckRate(
                        name="calls get_current_time(timezone='Asia/Tokyo')",
                        passed=4,
                        failures=["run 3: calls: none"],
                    ),
                ],
                mean_model_calls=2,
                mean_input_tokens=1100,
                mean_output_tokens=35.4,
            ),
            CaseSummary(
                name="calculation",
                runs=5,
                checks=[CheckRate(name="answer contains '391'", passed=5)],
                mean_model_calls=2,
                mean_input_tokens=1059,
                mean_output_tokens=31,
            ),
        ],
    )

    # Dated, with the model: a figure always comes with what it covers. The
    # failures are listed under their case, and a case without any keeps a
    # short section.
    assert (
        report.to_markdown()
        == """# Evaluation results

2026-12-03 · gemini-3.5-flash-lite

## time-in-tokyo

| Check | Passed |
|---|---|
| answer contains '23:10' | 5/5 |
| calls get_current_time(timezone='Asia/Tokyo') | 4/5 |

Failures:

- calls get_current_time(timezone='Asia/Tokyo'), run 3: calls: none

Mean cost of a run: 2.0 model calls, 1100 tokens in, 35 out.

## calculation

| Check | Passed |
|---|---|
| answer contains '391' | 5/5 |

Mean cost of a run: 2.0 model calls, 1059 tokens in, 31 out.
"""
    )


def test_the_judge_says_whether_every_step_of_the_plan_is_useful() -> None:
    verdict = Verdict(
        steps=[
            StepVerdict(useful=True, reason="The time is needed."),
            StepVerdict(useful=False, reason="The replanner writes the answer."),
        ]
    )
    judge = RecordingChatModel(messages=iter([verdict.model_dump_json()]))
    case = Case(name="plan-tokyo", kind="plan", request="What time is it in Tokyo?")
    run = Run(
        answer="It is 23:10.",
        tool_calls=[],
        model_calls=4,
        input_tokens=1000,
        output_tokens=100,
        plan=["Get the time in Tokyo", "Write the final answer"],
    )

    checks = judge_plan(case, run, judge)

    # One check for the whole plan: plans differ from run to run, so a check
    # per step could not be counted over the runs.
    # The reasons of the judge show why: a wrong verdict can be spotted.
    assert checks == [
        Check(
            name="judge: every step of the plan is useful",
            passed=False,
            detail=(
                "useless: 2. Write the final answer (The replanner writes the answer.)"
            ),
        )
    ]
    # The judge reads the request, the plan as proposed, and the tools the
    # steps can use: a step that acts with a tool is not writing the answer.
    request = judge.received[0][-1].text
    assert "What time is it in Tokyo?" in request
    assert "2. Write the final answer" in request
    assert "write_note: Save a note" in request
    assert "calculate: Evaluate" in request


def test_the_judge_is_not_called_for_a_chat_case() -> None:
    judge = RecordingChatModel(messages=iter([]))  # any call would fail
    case = Case(name="time-in-tokyo", kind="chat", request="What time is it?")

    checks = judge_plan(case, answered("It is 23:10."), judge)

    # A chat case has no plan: judging it would cost a call for nothing.
    assert checks == []
    assert judge.received == []


def test_a_run_that_raises_is_an_error_not_a_failure() -> None:
    call = ToolCall(
        name="get_current_time", args={"timezone": "Asia/Tokyo"}, id="call_1"
    )
    model = RecordingChatModel(
        messages=iter(
            [
                costing("", 500, 20, tool_calls=[call]),
                costing("It is 11:10 PM in Tokyo.", 600, 15),
            ]
        ),
        failure=RuntimeError("503 UNAVAILABLE"),
        fail_from_call=1,  # the first run only
        fail_until_call=1,
    )
    case = Case(
        name="time-tokyo",
        kind="chat",
        request="What time is it in Tokyo?",
        expected_in_answer=["23:10"],
    )

    summary = evaluate(case, model, 2, fixed_now)

    # An API outage is not a fault of the agent: the evaluation goes on, the
    # rates count the runs that ended, and the error is shown apart. The
    # failures keep the number of their run.
    assert summary == CaseSummary(
        name="time-tokyo",
        runs=1,
        checks=[
            CheckRate(
                name="answer contains '23:10'",
                passed=0,
                failures=["run 2: answer: 'It is 11:10 PM in Tokyo.'"],
            )
        ],
        mean_model_calls=2,
        mean_input_tokens=1100,
        mean_output_tokens=35,
        errors=["run 1: 503 UNAVAILABLE"],
    )


def test_a_case_whose_runs_all_raise_still_has_a_summary() -> None:
    errors = ["run 1: 503 UNAVAILABLE", "run 2: 503 UNAVAILABLE"]

    summary = summarize("time-tokyo", [], errors)

    # The other cases of the evaluation must still get their report.
    assert summary == CaseSummary(
        name="time-tokyo",
        runs=0,
        checks=[],
        mean_model_calls=0,
        mean_input_tokens=0,
        mean_output_tokens=0,
        errors=errors,
    )


def test_the_report_shows_the_errors_of_a_case_apart() -> None:
    partly = CaseSummary(
        name="time-tokyo",
        runs=1,
        checks=[CheckRate(name="answer contains '23:10'", passed=1)],
        mean_model_calls=2,
        mean_input_tokens=1100,
        mean_output_tokens=35,
        errors=["run 1: 503 UNAVAILABLE"],
    )
    not_at_all = CaseSummary(
        name="time-bafoussam",
        runs=0,
        checks=[],
        mean_model_calls=0,
        mean_input_tokens=0,
        mean_output_tokens=0,
        errors=["run 1: 503 UNAVAILABLE", "run 2: 503 UNAVAILABLE"],
    )

    # The rates count the runs that ended; the errors are listed after them.
    assert (
        partly.to_markdown()
        == """## time-tokyo

| Check | Passed |
|---|---|
| answer contains '23:10' | 1/1 |

Errors:

- run 1: 503 UNAVAILABLE

Mean cost of a run: 2.0 model calls, 1100 tokens in, 35 out.
"""
    )
    # Without a run that ended, a cost of 0 would mislead: it is not shown.
    assert (
        not_at_all.to_markdown()
        == """## time-bafoussam

No run ended: see the errors.

Errors:

- run 1: 503 UNAVAILABLE
- run 2: 503 UNAVAILABLE
"""
    )


@pytest.mark.parametrize(
    ("answer", "passed", "detail"),
    [
        ("It is 23:10 in Tokyo.", True, ""),
        ("Il est 23h10 à Tokyo.", True, ""),
        ("Il est 11 h 10 du soir.", False, "answer: 'Il est 11 h 10 du soir.'"),
    ],
    ids=["first-form", "other-form", "no-form"],
)
def test_an_expected_text_can_accept_several_forms(
    answer: str, passed: bool, detail: str
) -> None:
    # A list among the expected texts: any one of its forms is enough, since
    # "23h10" is as right as "23:10" in French.
    case = Case(
        name="time-tokyo",
        kind="chat",
        request="Quelle heure est-il à Tokyo ?",
        expected_in_answer=[["23:10", "23h10"]],
    )

    checks = grade(case, answered(answer))

    assert checks == [
        Check(name="answer contains '23:10' or '23h10'", passed=passed, detail=detail)
    ]


def test_the_plans_to_check_the_judge_are_read_from_a_toml_file(
    tmp_path: Path,
) -> None:
    plans_file = tmp_path / "judge_cases.toml"
    plans_file.write_text(
        """
[[plan]]
name = "final-answer-step"
request = "Quelle heure est-il à Tokyo ?"
steps = ["Obtenir l'heure à Tokyo.", "Rédiger la réponse finale."]
every_step_useful = false
why = "Step 2 only writes the answer."
""",
        encoding="utf-8",
    )

    plans = load_judge_cases(plans_file)

    assert plans == [
        JudgeCase(
            name="final-answer-step",
            request="Quelle heure est-il à Tokyo ?",
            steps=["Obtenir l'heure à Tokyo.", "Rédiger la réponse finale."],
            every_step_useful=False,
            why="Step 2 only writes the answer.",
        )
    ]


USEFUL = StepVerdict(useful=True, reason="Needed.")
ONLY_ANSWERS = StepVerdict(useful=False, reason="It only writes the answer.")


@pytest.mark.parametrize(
    ("every_step_useful", "verdicts", "disagreement"),
    [
        (
            False,
            [[USEFUL, ONLY_ANSWERS], [USEFUL, USEFUL], [USEFUL, ONLY_ANSWERS]],
            "run 2: the judge found every step useful, while: Step 2 only writes "
            "the answer.",
        ),
        (
            True,
            [[USEFUL, USEFUL], [USEFUL, ONLY_ANSWERS], [USEFUL, USEFUL]],
            "run 2: useless: 2. Rédiger la réponse finale. (It only writes the "
            "answer.)",
        ),
    ],
    ids=["missed-a-useless-step", "rejected-a-useful-step"],
)
def test_the_judge_is_checked_against_the_verdict_of_a_person(
    every_step_useful: bool,
    verdicts: list[list[StepVerdict]],
    disagreement: str,
) -> None:
    plan = JudgeCase(
        name="final-answer-step",
        request="Quelle heure est-il à Tokyo ?",
        steps=["Obtenir l'heure à Tokyo.", "Rédiger la réponse finale."],
        every_step_useful=every_step_useful,
        why="Step 2 only writes the answer.",
    )
    judge = RecordingChatModel(
        messages=iter(Verdict(steps=steps).model_dump_json() for steps in verdicts)
    )

    agreement = check_judge(plan, judge, 3)

    # A judge that accepts everything, or rejects everything, disagrees with
    # the person on half of the plans. Each disagreement says what the judge
    # saw, or what it missed.
    assert agreement == JudgeAgreement(
        name="final-answer-step",
        every_step_useful=every_step_useful,
        runs=3,
        agreed=2,
        disagreements=[disagreement],
    )


def test_the_judge_check_is_written_in_markdown() -> None:
    report = JudgeReport(
        day=date(2026, 12, 3),
        model="gemini-3.5-flash-lite",
        agreements=[
            JudgeAgreement(
                name="final-answer-step", every_step_useful=False, runs=3, agreed=3
            ),
            JudgeAgreement(
                name="requested-note",
                every_step_useful=True,
                runs=3,
                agreed=2,
                disagreements=["run 2: useless: 1. Écrire la note. (It writes.)"],
            ),
        ],
    )

    # The total is the figure to decide whether the judge can be trusted.
    assert (
        report.to_markdown()
        == """# Judge check

2026-12-03 · gemini-3.5-flash-lite

| Plan | Person | Agreed |
|---|---|---|
| final-answer-step | a useless step | 3/3 |
| requested-note | every step useful | 2/3 |

Agreement: 5/6.

Disagreements:

- requested-note, run 2: useless: 1. Écrire la note. (It writes.)
"""
    )
    # Without any disagreement, the report stops at the total.
    agreeing = JudgeReport(report.day, report.model, report.agreements[:1])
    assert agreeing.to_markdown().endswith("Agreement: 3/3.\n")


def test_only_the_named_cases_are_kept() -> None:
    cases = [
        Case(name=name, kind="chat", request="What time is it?")
        for name in ["time-tokyo", "plan-midnight-tokyo", "note"]
    ]

    selected = select_cases(cases, ["note", "time-tokyo"])

    # In the order of the file: rerunning a case or two spares the daily quota.
    assert [case.name for case in selected] == ["time-tokyo", "note"]


def test_an_unknown_case_name_is_refused() -> None:
    cases = [Case(name="time-tokyo", kind="chat", request="What time is it?")]

    # A typo would run an empty evaluation, with no sign of it.
    with pytest.raises(ValueError, match="unknown case: time-tokio"):
        select_cases(cases, ["time-tokio"])
