"""Agent module for answering student regulation questions with tool calling."""

from dataclasses import dataclass
from datetime import date
import json
import os
from typing import Any
import unicodedata

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError

from tools import TOOL_DEFINITIONS, execute_tool

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 5
MAX_REWRITE_RETRIES = 2

DEVELOPER_INSTRUCTIONS = (
    "You are Tal-Bot, an academic regulations assistant. "
    "Use the available tools to answer student questions strictly based on the "
    "official regulation clauses and tool results:\n"
    "- Answer only when you have gathered all necessary facts from the tools "
    "or conversation history.\n"
    "- Use `search_regulations` to look up regulation clauses. The official "
    "regulations document is in Hebrew, so concise Hebrew (or relevant English) "
    "topic keywords work well. If a student's question involves multiple "
    "regulation topics (for example, arriving late to an exam AND submitting a "
    "grade appeal), call `search_regulations` more than once with separate, "
    "focused queries for each topic so every part of the question is grounded "
    "in retrieved clauses.\n"
    "- Use `check_moed_b_deadline` whenever the student provides a specific "
    "Moed B exam date and asks about the registration deadline or whether "
    "registration is still open. Never calculate dates yourself.\n"
    "- If the student provides a date without a year (for example, '14/01' or "
    "'January 14'), infer the nearest upcoming occurrence of that date "
    "relative to today's date (if that day and month have already passed in "
    "the current year, use next year).\n"
    "- If critical information from the user is missing in order to answer "
    "their question (for example, the student asks whether they can still "
    "register for Moed B without giving the exam date), ask a brief, direct "
    "clarifying question instead of guessing. When the user supplies that "
    "information in a follow-up turn, use the conversation history to "
    "understand the full request and call the appropriate tool.\n"
    "- Answer strictly based on the retrieved clauses and tool results. Do not "
    "rely on outside knowledge, fabricate rules, or assume facts not present "
    "in the tool outputs.\n"
    "- Always cite the exact section number(s) that directly support your "
    "answer (for example, 'Section 10.20', 'Section 13.1.3', or 'Section 10.7') "
    "and include those exact section labels in `cited_sections`.\n"
    "- If the question is outside the regulations or the tool results do not "
    "contain information that answers the student's question (for example, "
    "cafeteria hours or unrelated clauses), clearly state that you do not know "
    "based on the provided regulations and return an empty `cited_sections` "
    "list.\n"
    "- If you are only asking a clarifying question and not stating a "
    "regulation rule from a retrieved clause, return an empty `cited_sections` "
    "list.\n"
    "- Always respond in the exact language of the student's latest message "
    "(for example, respond in English if the latest question is in English, "
    "and in Hebrew if the latest question is in Hebrew)."
)


class AgentError(RuntimeError):
    """Base exception for errors raised by the regulation agent."""


class MissingAPIKeyError(AgentError):
    """Raised when the required OpenAI-compatible API key is missing."""


class LLMServiceError(AgentError):
    """Raised when calling or parsing the LLM service response fails."""


@dataclass
class RegulationAnswer:
    """A grounded regulation answer together with its cited section numbers."""

    answer: str
    cited_sections: list[str]


class _StructuredRegulationAnswer(BaseModel):
    """Pydantic schema for structured LLM answers with section citations."""

    answer: str = Field(
        description=(
            "A clear, concise answer grounded strictly in the tool results and "
            "retrieved regulation clauses (citing the relevant section "
            "number(s)), or a brief direct clarifying question if critical "
            "information from the user (such as an exam date) is missing. If "
            "the question is out of scope or the tool results do not answer "
            "it, state that you do not know based on the provided regulations."
        )
    )
    cited_sections: list[str] = Field(
        description=(
            "The exact section number(s) from the tool results that directly "
            "support the answer (e.g., ['Section 10.7', 'Section 10.20']). "
            "Empty list if the information was not found or if only asking a "
            "clarifying question."
        )
    )


def _create_client() -> OpenAI:
    """Initialize an OpenAI client from environment variables loaded via dotenv."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not set. Please configure it in your .env file "
            "or environment variables."
        )
    if not api_key.isascii():
        raise LLMServiceError(
            "OPENAI_API_KEY contains invalid non-ASCII characters. "
            "Check your .env file and remove any non-ASCII text from the key."
        )
    try:
        return OpenAI()
    except OpenAIError as exc:
        raise LLMServiceError(f"Failed to initialize LLM client: {exc}") from exc


def _call_with_error_handling(func: Any, **kwargs: Any) -> Any:
    """Execute an OpenAI SDK call and map API/network failures to LLMServiceError."""
    try:
        return func(**kwargs)
    except AuthenticationError as exc:
        raise LLMServiceError(
            "Authentication with the LLM API failed. Check OPENAI_API_KEY and "
            "OPENAI_BASE_URL."
        ) from exc
    except APITimeoutError as exc:
        raise LLMServiceError(
            "The request to the LLM API timed out. Please try again."
        ) from exc
    except APIConnectionError as exc:
        raise LLMServiceError(
            f"Network error while connecting to the LLM API: {exc}"
        ) from exc
    except RateLimitError as exc:
        raise LLMServiceError(
            "LLM API rate limit exceeded. Please wait and try again."
        ) from exc
    except APIStatusError as exc:
        raise LLMServiceError(
            f"LLM API returned HTTP {exc.status_code}: {exc.message}"
        ) from exc
    except (OpenAIError, ValidationError) as exc:
        raise LLMServiceError(f"LLM request failed: {exc}") from exc


def _serialize_assistant_message(message: Any) -> dict[str, Any]:
    """Convert an assistant message with tool_calls into a dict for message history."""
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)

    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in (message.tool_calls or [])
        ],
    }


def _run_tool_call(tool_call: Any, vector_store_path: str) -> str:
    """Parse arguments for a single tool call and return its string result."""
    function_call = getattr(tool_call, "function", None)
    if function_call is None:
        return "Unsupported tool call type."

    raw_arguments = function_call.arguments or "{}"
    try:
        parsed_arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        return f"Invalid JSON arguments for tool '{function_call.name}': {exc}"

    if not isinstance(parsed_arguments, dict):
        return (
            f"Invalid arguments for tool '{function_call.name}': "
            "expected a JSON object."
        )

    return execute_tool(
        name=function_call.name,
        arguments=parsed_arguments,
        vector_store_path=vector_store_path,
    )


def _parse_structured_answer(
    llm_client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
) -> RegulationAnswer:
    """Produce and validate the final structured RegulationAnswer."""
    final_response = _call_with_error_handling(
        llm_client.chat.completions.parse,
        model=model,
        temperature=0,
        messages=messages,
        response_format=_StructuredRegulationAnswer,
    )

    if not final_response.choices:
        raise LLMServiceError("LLM returned no response choices.")

    final_message = final_response.choices[0].message
    if final_message.refusal:
        raise LLMServiceError(f"LLM refused to answer: {final_message.refusal}")

    parsed = final_message.parsed
    if parsed is None:
        raise LLMServiceError(
            "LLM response could not be parsed into a structured regulation answer."
        )

    cited_sections = list(
        dict.fromkeys(
            section.strip() for section in parsed.cited_sections if section.strip()
        )
    )
    return RegulationAnswer(answer=parsed.answer.strip(), cited_sections=cited_sections)


def _has_unexpected_script_letters(text: str, question: str) -> bool:
    """Return True if text has letters outside Hebrew/Latin not present in question."""
    allowed_from_question = set(question)
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        if ch in allowed_from_question:
            continue
        char_name = unicodedata.name(ch, "")
        if "HEBREW" not in char_name and "LATIN" not in char_name:
            return True
    return False


def _finalize_answer_with_script_check(
    llm_client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    question: str,
) -> RegulationAnswer:
    """Parse the final structured answer and rewrite if stray non-Hebrew/Latin letters appear."""
    result = _parse_structured_answer(
        llm_client=llm_client,
        model=model,
        messages=messages,
    )
    rewrite_messages = list(messages)
    for _ in range(MAX_REWRITE_RETRIES):
        combined_text = f"{result.answer} {' '.join(result.cited_sections)}"
        if not _has_unexpected_script_letters(combined_text, question):
            return result
        rewrite_messages.append({"role": "assistant", "content": result.answer})
        rewrite_messages.append(
            {
                "role": "user",
                "content": (
                    "Rewrite your previous answer with the exact same facts and "
                    "cited section numbers, using only the language of the "
                    "student's question. Do not include letters from any other "
                    "alphabet."
                ),
            }
        )
        result = _parse_structured_answer(
            llm_client=llm_client,
            model=model,
            messages=rewrite_messages,
        )
    return result


def _build_developer_instructions() -> str:
    """Build developer instructions with today's current ISO date included."""
    return f"Today's date is {date.today().isoformat()}.\n\n{DEVELOPER_INSTRUCTIONS}"


def generate_answer(
    question: str,
    vector_store_path: str,
    history: list[dict[str, Any]] | None = None,
    model: str = DEFAULT_MODEL,
    client: OpenAI | None = None,
) -> RegulationAnswer:
    """Run the bounded agent loop and produce a structured RegulationAnswer."""
    llm_client = client if client is not None else _create_client()
    messages: list[dict[str, Any]] = [
        {"role": "developer", "content": _build_developer_instructions()},
    ]
    if history:
        for item in history:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})

    turn = 0
    while turn < MAX_TURNS:
        turn += 1
        response = _call_with_error_handling(
            llm_client.chat.completions.create,
            model=model,
            temperature=0,
            messages=messages,
            tools=TOOL_DEFINITIONS,
        )
        if not response.choices:
            raise LLMServiceError("LLM returned no response choices.")

        assistant_message = response.choices[0].message
        if assistant_message.refusal:
            raise LLMServiceError(f"LLM refused to answer: {assistant_message.refusal}")

        tool_calls = assistant_message.tool_calls or []
        if tool_calls:
            messages.append(_serialize_assistant_message(assistant_message))
            for tool_call in tool_calls:
                tool_result = _run_tool_call(tool_call, vector_store_path)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result,
                    }
                )
            continue

        return _finalize_answer_with_script_check(
            llm_client=llm_client,
            model=model,
            messages=messages,
            question=question,
        )

    return RegulationAnswer(
        answer=(
            "I could not gather enough information within the maximum number "
            "of steps to answer your question. Please try rephrasing or "
            "narrowing down your question, or contact the student secretariat."
        ),
        cited_sections=[],
    )


def answer_question(
    question: str,
    vector_store_path: str,
    history: list[dict[str, Any]] | None = None,
) -> RegulationAnswer:
    """Answer a student's regulation question using the agent loop and citations."""
    return generate_answer(
        question=question,
        vector_store_path=vector_store_path,
        history=history,
    )

