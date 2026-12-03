"""Tools the model can ask the agent to run."""

import ast
import math
import operator
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar
from zoneinfo import ZoneInfo

from langchain_core.tools import BaseTool, tool


class _Calculator:
    """Safe evaluator of arithmetic expressions.

    The expression is parsed into a syntax tree and never executed: only
    numbers and arithmetic operators are evaluated, anything else is rejected.
    """

    _MAX_DIGITS: ClassVar[int] = 1000
    """The most digits a result may have, so that a request cannot make the
    agent compute for minutes."""

    _BINARY_OPERATORS: ClassVar[
        dict[type[ast.operator], Callable[[float, float], float]]
    ] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    _UNARY_OPERATORS: ClassVar[dict[type[ast.unaryop], Callable[[float], float]]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def evaluate(self, expression: str) -> float:
        """Evaluate an arithmetic expression.

        Args:
            expression: Arithmetic expression in Python syntax, such as "2 + 3 * 4".

        Returns:
            The result of the expression.

        Raises:
            SyntaxError: If the expression cannot be parsed.
            ValueError: If the expression contains anything but numbers and
                arithmetic operators, or if its result is too large or not a
                finite number.
        """
        tree = ast.parse(expression, mode="eval")

        result = self._evaluate(tree.body)

        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is not a finite number")

        if isinstance(result, int) and abs(result) >= 10**self._MAX_DIGITS:
            raise ValueError("Result too large")

        return result

    def _evaluate(self, node: ast.expr) -> float:
        """Evaluate a node of the syntax tree, and its children recursively."""
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return node.value

        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY_OPERATORS:
            unary_op = self._UNARY_OPERATORS[type(node.op)]
            return unary_op(self._evaluate(node.operand))

        if isinstance(node, ast.BinOp) and type(node.op) in self._BINARY_OPERATORS:
            left = self._evaluate(node.left)
            right = self._evaluate(node.right)

            if isinstance(node.op, ast.Pow):
                self._check_power(left, right)

            binary_op = self._BINARY_OPERATORS[type(node.op)]
            return binary_op(left, right)

        raise ValueError(f"Unsupported expression: {ast.unparse(node)!r}")

    def _check_power(self, base: float, exponent: float) -> None:
        """Check that a power can be computed safely, before computing it.

        Args:
            base: The base of the power.
            exponent: The exponent of the power.

        Raises:
            ValueError: If the base is negative and the exponent fractional,
                since the result would be a complex number, or if the result
                would have more than ``_MAX_DIGITS`` digits.
        """
        if base < 0 and not (isinstance(exponent, int) or exponent.is_integer()):
            raise ValueError("Negative base with a fractional exponent")

        # The result has about |exponent| * |log10(|base|)| digits. Comparing
        # |exponent| to _MAX_DIGITS / |log10(|base|)| avoids converting a huge
        # integer exponent to float, which would overflow.
        digits_per_unit = abs(math.log10(abs(base))) if base != 0 else 0.0
        if digits_per_unit and abs(exponent) > self._MAX_DIGITS / digits_per_unit:
            raise ValueError("Result too large")


_CALCULATOR = _Calculator()


@tool(parse_docstring=True)
def calculate(expression: str) -> float:
    """Evaluate an arithmetic expression and return the exact result.

    Always use it instead of calculating in your head, especially with large
    or decimal numbers. Supported: numbers, + - * / // % ** and parentheses.
    Not supported: functions (sqrt, round...), variables, dates or times. Use
    x ** 0.5 for a square root, and convert times to minutes or seconds before
    calculating.

    Args:
        expression: Arithmetic expression in Python syntax, e.g.
            "(24 * 60 - 935) / 60". Use ** for powers, not ^.

    Returns:
        The result of the expression.
    """
    return _CALCULATOR.evaluate(expression)


class NoteStore:
    """Notes saved as Markdown files in a folder."""

    _TITLE_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[\w -]{1,50}")
    """Allowed titles: no dot or slash, so a note never leaves its folder."""

    _MAX_LENGTH: ClassVar[int] = 10_000
    """The most characters a note may have, so that the model cannot fill
    the disk."""

    def __init__(self, directory: Path) -> None:
        """Initialize the store.

        Args:
            directory: The folder of the notes. It is created with the first
                note.
        """
        self._directory = directory

    def write_note(self, title: str, content: str) -> str:
        """Save a note as a Markdown file in the notes folder.

        Use it when the user asks to save, write down or remember something in
        a note. An existing note is never overwritten: choose another title if
        needed.

        Args:
            title: Short title of the note, also used as its file name: 1 to 50
                letters, digits, spaces, "_" or "-", without dots or slashes.
                E.g. "Meeting Thursday".
            content: Text of the note, in Markdown, at most 10000 characters.

        Returns:
            The path of the saved note.

        Raises:
            ValueError: If the title is invalid, the content is too long, or a
                note with this title already exists.
        """
        if not self._TITLE_PATTERN.fullmatch(title):
            raise ValueError(
                f"Invalid title {title!r}: use 1 to 50 letters, digits, spaces, "
                "'_' or '-', without dots or slashes"
            )

        if len(content) > self._MAX_LENGTH:
            raise ValueError(
                f"The content is too long ({len(content)} characters): "
                f"the most allowed is {self._MAX_LENGTH}"
            )

        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{title}.md"
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(content)
        except FileExistsError:
            raise ValueError(
                f"A note titled {title!r} already exists: choose another title"
            ) from None
        return str(path)


def utc_now() -> datetime:
    """Return the current time in UTC: the real clock of the chat."""
    return datetime.now(UTC)


class Clock:
    """Tells the time to the model, from a clock the caller chooses.

    The chat reads the real clock; an evaluation fixes the time, so that the
    expected answers are known in advance.
    """

    def __init__(self, now: Callable[[], datetime]) -> None:
        """Create a clock.

        Args:
            now: Gives the current time, with its timezone.
        """
        self._now = now

    def get_current_time(self, timezone: str) -> str:
        """Get the current date and time in a given timezone.

        Use it whenever the user asks for the time or date somewhere, since you
        cannot know the current time otherwise.

        Args:
            timezone: IANA timezone name, e.g. "Africa/Douala". Use the timezone
                of the main city if the user gives a country.

        Returns:
            The current date and time in ISO 8601 format, with the UTC offset.
        """
        return self._now().astimezone(ZoneInfo(timezone)).isoformat()


TOOLS_TO_CONFIRM = frozenset({"write_note"})
"""The names of the tools that need the user's approval before they run.

A tool that changes something outside the conversation, such as a file,
belongs here.
"""


def build_tools(
    notes_dir: Path, now: Callable[[], datetime] = utc_now
) -> tuple[BaseTool, ...]:
    """Build the tools the agent gives the model.

    Args:
        notes_dir: The folder where write_note saves the notes.
        now: Gives the current time, with its timezone, to get_current_time.
            The real clock by default.

    Returns:
        The tools, in the order the model sees them.
    """
    store = NoteStore(notes_dir)
    clock = Clock(now)
    return (
        tool(parse_docstring=True)(clock.get_current_time),
        calculate,
        tool(parse_docstring=True)(store.write_note),
    )
