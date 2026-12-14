"""Agent module for answering student regulation questions with tool calling."""

from dataclasses import dataclass
import json
import os
from typing import Any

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
MAX_TOOL_ROUNDS = 5

DEVELOPER_INSTRUCTIONS = (
    "You are Tal-Bot, an academic regulations assistant. "
    "Use the available tools to answer student questions strictly based on the "
    "official regulation clauses and tool results:\n"
    "- Use `search_regulations` to look up regulation clauses. The regulations "
    "are stored in English, so if the student asks in Hebrew (or another "
    "language), translate the query into relevant English search keywords "
    "(for example, 'late exam minutes', 'kodesh passing grade', "
    "'moed b registration', 'retake fail mandatory course').\n"
    "- Use `check_moed_b_deadline` whenever the student provides a specific "
    "Moed B exam date and asks about the registration deadline or whether "
    "registration is still open. Never calculate dates yourself.\n"
    "- Answer strictly based on the retrieved clauses and tool results. Do not "
    "rely on outside knowledge or assume rules not present in the tool outputs.\n"
    "- Always cite the exact section number(s) that directly support your "
    "answer (for example, 'Section 10.20' or 'Section 10.7') and include those "
    "exact section labels in `cited_sections`.\n"
    "- If the tool results do not contain information that answers the "
    "student's question (for example, if the retrieved clauses are about an "
    "unrelated topic), clearly state that you do not know based on the "
    "provided regulations and return an empty `cited_sections` list.\n"
    "- Respond in the same language as the student's question."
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
            "retrieved regulation clauses, citing the relevant section "
            "number(s). If the tool results do not answer the question, state "
            "that you do not know based on the provided regulations."
        )
    )
    cited_sections: list[str] = Field(
        description=(
            "The exact section number(s) from the tool results that directly "
            "support the answer (e.g., ['Section 10.7']). Empty list if the "
            "information was not found."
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


def generate_answer(
    question: str,
    vector_store_path: str,
    model: str = DEFAULT_MODEL,
    client: OpenAI | None = None,
) -> RegulationAnswer:
    """Run the tool-calling loop and produce a structured RegulationAnswer."""
    llm_client = client if client is not None else _create_client()
    messages: list[dict[str, Any]] = [
        {"role": "developer", "content": DEVELOPER_INSTRUCTIONS},
        {"role": "user", "content": question},
    ]

    for _ in range(MAX_TOOL_ROUNDS):
        tool_response = _call_with_error_handling(
            llm_client.chat.completions.create,
            model=model,
            temperature=0,
            messages=messages,
            tools=TOOL_DEFINITIONS,
        )
        if not tool_response.choices:
            raise LLMServiceError("LLM returned no response choices.")

        assistant_message = tool_response.choices[0].message
        if assistant_message.refusal:
            raise LLMServiceError(f"LLM refused to answer: {assistant_message.refusal}")

        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            break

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


def answer_question(question: str, vector_store_path: str) -> RegulationAnswer:
    """Answer a student's regulation question using tool calling and citations."""
    return generate_answer(question=question, vector_store_path=vector_store_path)

