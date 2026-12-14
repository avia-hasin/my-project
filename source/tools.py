"""Tool definitions and implementations for Tal-Bot."""

from datetime import date, datetime, timedelta
import re
from typing import Any

from rag import retrieve_clauses

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MOED_B_DEADLINE_DAYS = 7

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_regulations",
            "description": (
                "Search the official student regulations for clauses relevant to "
                "the student's question. The regulations index is in English, so "
                "if the user asks in Hebrew or another language, pass relevant "
                "English search keywords (for example: 'late exam minutes', "
                "'kodesh passing grade', 'moed b registration', "
                "'retake fail mandatory course')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "English search keywords describing the student's "
                            "regulation question."
                        ),
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_moed_b_deadline",
            "description": (
                "Deterministically calculate the exact Moed B registration "
                "deadline (7 days before the exam date, per Section 10.7) and "
                "check whether registration is still open as of today. Use this "
                "tool whenever the student provides a specific Moed B exam date "
                "and asks until when they can register or whether registration is "
                "still open."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exam_date": {
                        "type": "string",
                        "description": (
                            "The Moed B exam date in YYYY-MM-DD format "
                            "(for example, '2026-12-25')."
                        ),
                    }
                },
                "required": ["exam_date"],
                "additionalProperties": False,
            },
        },
    },
]


def search_regulations(query: str, vector_store_path: str) -> str:
    """Retrieve regulation clauses for a query and format them as text."""
    clauses = retrieve_clauses(query, vector_store_path)
    if not clauses:
        return "No relevant regulation clauses were found."
    return "\n".join(f"[{clause.section}] {clause.text}" for clause in clauses)


def check_moed_b_deadline(exam_date: str) -> str:
    """Calculate the Moed B registration deadline (Section 10.7) and status."""
    cleaned_date = exam_date.strip()
    if not _DATE_PATTERN.match(cleaned_date):
        return (
            f"Invalid exam date '{exam_date}'. "
            "Please provide the exam date in YYYY-MM-DD format (e.g., 2026-12-25)."
        )

    try:
        parsed_exam_date = datetime.strptime(cleaned_date, "%Y-%m-%d").date()
    except ValueError:
        return (
            f"Invalid calendar date '{exam_date}'. "
            "Please provide a valid date in YYYY-MM-DD format (e.g., 2026-12-25)."
        )

    today = date.today()
    deadline = parsed_exam_date - timedelta(days=MOED_B_DEADLINE_DAYS)

    if today > parsed_exam_date:
        status = "closed (the exam date has already passed)"
    elif today <= deadline:
        days_left = (deadline - today).days
        status = f"open ({days_left} day(s) remaining until the deadline)"
    else:
        status = "closed (the registration deadline has passed)"

    return (
        "[Section 10.7] Registration for Moed B is done via Lev-Net up to "
        f"{MOED_B_DEADLINE_DAYS} days before the exam date (not including the "
        "day of the exam).\n"
        f"Exam date: {parsed_exam_date.isoformat()}\n"
        f"Registration deadline: {deadline.isoformat()}\n"
        f"Today's date: {today.isoformat()}\n"
        f"Registration status: {status}."
    )


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    vector_store_path: str,
) -> str:
    """Dispatch a tool call by name and return its string output."""
    if name == "search_regulations":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return "Invalid arguments for search_regulations: 'query' must be a non-empty string."
        return search_regulations(query=query, vector_store_path=vector_store_path)

    if name == "check_moed_b_deadline":
        exam_date = arguments.get("exam_date")
        if not isinstance(exam_date, str) or not exam_date.strip():
            return (
                "Invalid arguments for check_moed_b_deadline: 'exam_date' must be "
                "a non-empty string in YYYY-MM-DD format."
            )
        return check_moed_b_deadline(exam_date=exam_date)

    return f"Unknown tool: '{name}'."
