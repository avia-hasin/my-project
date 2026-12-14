"""Agent module for answering student regulation questions with citations."""

from dataclasses import dataclass
import os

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

from rag import RegulationClause, retrieve_clauses

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"

DEVELOPER_INSTRUCTIONS = (
    "You are Tal-Bot, an academic regulations assistant. "
    "Answer the student's question strictly based on the retrieved regulation "
    "clauses provided in the user message. "
    "Cite the exact section number(s) from the provided clauses that support "
    "your answer (for example, 'Section 2.4') and include those exact section "
    "numbers in `cited_sections`. "
    "Do not rely on outside knowledge or assume rules not stated in the clauses. "
    "If the provided clauses do not contain the answer to the student's question, "
    "clearly state that you do not know based on the provided regulations and "
    "return an empty `cited_sections` list."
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
            "A clear, concise answer grounded strictly in the retrieved "
            "regulation clauses, citing the relevant section number(s). If "
            "the clauses do not contain the answer, state that you do not "
            "know based on the provided regulations."
        )
    )
    cited_sections: list[str] = Field(
        description=(
            "The exact section number(s) from the retrieved clauses that "
            "support the answer (e.g., ['Section 2.4']). Empty list if the "
            "clauses do not answer the question."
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


def build_prompt(question: str, clauses: list[RegulationClause]) -> str:
    """Build the user message from the student's question and retrieved clauses."""
    if clauses:
        context = "\n".join(f"[{clause.section}] {clause.text}" for clause in clauses)
    else:
        context = "(No regulation clauses retrieved.)"
    return (
        f"Retrieved regulation clauses:\n{context}\n\n"
        f"Student question: {question}"
    )


def generate_answer(
    prompt: str,
    model: str = DEFAULT_MODEL,
    client: OpenAI | None = None,
) -> RegulationAnswer:
    """Generate a grounded regulation answer using structured LLM output."""
    llm_client = client if client is not None else _create_client()

    try:
        response = llm_client.chat.completions.parse(
            model=model,
            temperature=0,
            messages=[
                {"role": "developer", "content": DEVELOPER_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
            response_format=_StructuredRegulationAnswer,
        )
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

    if not response.choices:
        raise LLMServiceError("LLM returned no response choices.")

    message = response.choices[0].message
    if message.refusal:
        raise LLMServiceError(f"LLM refused to answer: {message.refusal}")

    parsed = message.parsed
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
    """Retrieve relevant clauses and generate a grounded answer citing the section."""
    clauses = retrieve_clauses(question, vector_store_path)
    prompt = build_prompt(question, clauses)
    return generate_answer(prompt)

