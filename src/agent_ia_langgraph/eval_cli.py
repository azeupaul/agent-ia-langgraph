"""Command line of the evaluation: run the cases with Gemini, write the report."""

import argparse
import os
from datetime import UTC, date, datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from agent_ia_langgraph.cli import DEFAULT_MODEL
from agent_ia_langgraph.evaluation import (
    Case,
    JudgeReport,
    Report,
    check_judge,
    evaluate,
    load_cases,
    load_judge_cases,
    select_cases,
)

FIXED_NOW = datetime(2026, 12, 2, 14, 10, tzinfo=UTC)
"""The time of every run: 23:10 in Tokyo, 15:10 in Bafoussam."""

CASES = Path("eval/cases.toml")
RESULTS = Path("eval/results.md")
JUDGE_CASES = Path("eval/judge_cases.toml")
JUDGE_CHECK = Path("eval/judge_check.md")


def fixed_now() -> datetime:
    """Return the fixed time of the evaluation, so that answers are known."""
    return FIXED_NOW


def evaluate_agent(
    cases: list[Case], model: BaseChatModel, model_name: str, runs: int
) -> str:
    """Run the cases with the agent, and return the report in Markdown.

    Args:
        cases: The cases to run.
        model: The chat model of the agent and of the judge.
        model_name: The name of the model, for the report.
        runs: How many times to run each case.
    """
    summaries = [evaluate(case, model, runs, fixed_now) for case in cases]
    return Report(day=date.today(), model=model_name, cases=summaries).to_markdown()


def check_the_judge(
    plans_file: Path, model: BaseChatModel, model_name: str, runs: int
) -> str:
    """Have the judge judge the plans written by hand, and return the report.

    Args:
        plans_file: The TOML file of the plans, with the verdicts of a person.
        model: The chat model of the judge.
        model_name: The name of the model, for the report.
        runs: How many times to judge each plan.
    """
    agreements = []
    for plan in load_judge_cases(plans_file):
        print(f"{plan.name}: {runs} judgements", flush=True)
        agreements.append(check_judge(plan, model, runs))
    return JudgeReport(
        day=date.today(), model=model_name, agreements=agreements
    ).to_markdown()


def main() -> None:
    """Run the evaluation, or check the judge, with Gemini; write the report.

    The configuration comes from the environment, which the .env file can
    fill, as for the chat: GEMINI_API_KEY (required) and GEMINI_MODEL
    (optional). The cases, the number of runs and the report file are options;
    --only runs some cases only, to spare the daily quota of the API.
    With --judge, the judge judges plans written by hand instead, and the
    report gives how often it agrees with the verdicts of a person.
    Every run calls Gemini: an evaluation costs tokens.
    """
    parser = argparse.ArgumentParser(
        prog="agent-eval",
        description="Run the evaluation cases with Gemini and write the report.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help=f"check the judge on the plans of {JUDGE_CASES} instead",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        help=f"the TOML file of the cases (default: {CASES}, or {JUDGE_CASES} "
        "with --judge)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="run only the cases with these names, to spare the daily quota",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="how many times to run each case (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=f"the Markdown report to write (default: {RESULTS}, or {JUDGE_CHECK} "
        "with --judge)",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.judge and args.only:
        parser.error("--only selects evaluation cases, not the plans of --judge")
    cases_file = args.cases or (JUDGE_CASES if args.judge else CASES)
    output = args.output or (JUDGE_CHECK if args.judge else RESULTS)
    if not args.judge:
        # Read and select the cases before any call: a typo costs nothing.
        cases = load_cases(cases_file)
        if args.only:
            try:
                cases = select_cases(cases, args.only)
            except ValueError as error:
                parser.error(str(error))

    load_dotenv()
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    model = ChatGoogleGenerativeAI(model=model_name)

    if args.judge:
        report = check_the_judge(cases_file, model, model_name, args.runs)
    else:
        report = evaluate_agent(cases, model, model_name, args.runs)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Report written to {output}")
