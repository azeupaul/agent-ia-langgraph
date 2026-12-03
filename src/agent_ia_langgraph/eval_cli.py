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
    CaseSummary,
    Graded,
    Report,
    grade,
    judge_plan,
    load_cases,
    run_case,
    summarize,
)

FIXED_NOW = datetime(2026, 12, 2, 14, 10, tzinfo=UTC)
"""The time of every run: 23:10 in Tokyo, 15:10 in Bafoussam."""


def fixed_now() -> datetime:
    """Return the fixed time of the evaluation, so that answers are known."""
    return FIXED_NOW


def evaluate(case: Case, model: BaseChatModel, runs: int) -> CaseSummary:
    """Run a case several times, grade each run, and sum up the results.

    The same model answers and judges the plans.

    Args:
        case: The case to run.
        model: The chat model of the agent and of the judge.
        runs: How many times to run the case.

    Returns:
        The pass rate of each check, and the mean cost of a run.
    """
    graded = []
    for number in range(1, runs + 1):
        print(f"{case.name}: run {number}/{runs}", flush=True)
        run = run_case(case, model, fixed_now)
        graded.append(Graded(run, grade(case, run) + judge_plan(case, run, model)))
    return summarize(case.name, graded)


def main() -> None:
    """Run the evaluation with Gemini and write the report in Markdown.

    The configuration comes from the environment, which the .env file can
    fill, as for the chat: GEMINI_API_KEY (required) and GEMINI_MODEL
    (optional). The cases, the number of runs and the report file are options.
    Every run calls Gemini: an evaluation costs tokens.
    """
    parser = argparse.ArgumentParser(
        prog="agent-eval",
        description="Run the evaluation cases with Gemini and write the report.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("eval/cases.toml"),
        help="the TOML file of the cases (default: %(default)s)",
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
        default=Path("eval/results.md"),
        help="the Markdown report to write (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    load_dotenv()
    cases = load_cases(args.cases)
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    model = ChatGoogleGenerativeAI(model=model_name)

    summaries = [evaluate(case, model, args.runs) for case in cases]

    report = Report(day=date.today(), model=model_name, cases=summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.to_markdown(), encoding="utf-8")
    print(f"Report written to {args.output}")
