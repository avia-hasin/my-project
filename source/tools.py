"""Tool definitions and implementations for Tal-Bot."""

from datetime import date, datetime, timedelta
import re
from typing import Any

from rag import retrieve_clauses

_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DM_SLASH_PATTERN = re.compile(r"^(\d{1,2})[/.](\d{1,2})$")
_MD_DASH_PATTERN = re.compile(r"^(\d{1,2})-(\d{1,2})$")

MOED_B_DEADLINE_DAYS = 7

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_regulations",
            "description": (
                "Search the official student regulations for clauses relevant to "
                "the student's question. The regulations document is in Hebrew, so "
                "always pass concise Hebrew search keywords, even when the "
                "student asks in English (for example: 'איחור לבחינה דקות', "
                "'ציון עובר לימודי קודש', 'הרשמה למועד ב', "
                "'קורס חובה נכשל חזרה')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Concise Hebrew search keywords describing the "
                            "student's regulation question (always in Hebrew, "
                            "even if the student asked in English)."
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
                            "(for example, '2026-12-25'), or without a year "
                            "as DD/MM or MM-DD (for example, '14/01' or '01-14')."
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


def _resolve_nearest_upcoming_date(month: int, day: int, today: date) -> date | None:
    """Resolve a month/day without a year to the nearest calendar date >= today."""
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None

    for year_offset in range(0, 9):
        year = today.year + year_offset
        try:
            candidate = date(year, month, day)
        except ValueError:
            if month == 2 and day == 29:
                continue
            return None
        if candidate >= today:
            return candidate
    return None


def _parse_exam_date(cleaned_date: str, today: date) -> tuple[date | None, bool]:
    """Parse YYYY-MM-DD, DD/MM (or DD.MM), or MM-DD into a concrete date.

    Returns (parsed_date, matched_format).
    """
    if _ISO_DATE_PATTERN.match(cleaned_date):
        try:
            return datetime.strptime(cleaned_date, "%Y-%m-%d").date(), True
        except ValueError:
            return None, True

    dm_match = _DM_SLASH_PATTERN.match(cleaned_date)
    if dm_match:
        day, month = int(dm_match.group(1)), int(dm_match.group(2))
        return _resolve_nearest_upcoming_date(month=month, day=day, today=today), True

    md_match = _MD_DASH_PATTERN.match(cleaned_date)
    if md_match:
        first, second = int(md_match.group(1)), int(md_match.group(2))
        if 1 <= first <= 12:
            month, day = first, second
        elif 1 <= second <= 12:
            day, month = first, second
        else:
            return None, True
        return _resolve_nearest_upcoming_date(month=month, day=day, today=today), True

    return None, False


def check_moed_b_deadline(exam_date: str) -> str:
    """Calculate the Moed B registration deadline (Section 10.7) and status."""
    cleaned_date = exam_date.strip()
    today = date.today()
    parsed_exam_date, matched_format = _parse_exam_date(cleaned_date, today)

    if not matched_format:
        return (
            f"Invalid exam date '{exam_date}'. "
            "Please provide the exam date in YYYY-MM-DD format (e.g., 2026-12-25) "
            "or without a year as DD/MM or MM-DD (e.g., 14/01 or 01-14)."
        )

    if parsed_exam_date is None:
        return (
            f"Invalid calendar date '{exam_date}'. "
            "Please provide a valid date in YYYY-MM-DD, DD/MM, or MM-DD format."
        )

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
