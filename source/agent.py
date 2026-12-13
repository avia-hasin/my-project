"""Agent module for answering student regulation questions with citations."""

from dataclasses import dataclass

from rag import RegulationClause, retrieve_clauses


@dataclass
class RegulationAnswer:
    """A grounded regulation answer together with its cited section numbers."""

    answer: str
    cited_sections: list[str]


# Hardcoded stub LLM responses keyed by the retrieved section numbers.
_STUB_RESPONSES: dict[tuple[str, ...], str] = {
    ("Section 2.4",): "The minimum passing grade in Kodesh studies is 65.",
    ("Section 10.7",): (
        "Registration for Moed B is done via Lev-Net up to 7 days before "
        "the exam date (not including the day of the exam)."
    ),
    ("Section 10.20",): (
        "Yes, you may enter and take the exam if you are less than 30 minutes "
        "late, but you will not receive extra time to compensate for the delay."
    ),
    ("Section 7.5", "Section 8.1"): (
        "You must retake a failed mandatory course at the nearest opportunity. "
        "You can only register for a course twice; failing it a second time "
        "prevents getting a degree in that department without special "
        "committee approval."
    ),
}


def build_prompt(question: str, clauses: list[RegulationClause]) -> str:
    """Build a grounded prompt from the student's question and retrieved clauses."""
    context = "\n".join(f"[{clause.section}] {clause.text}" for clause in clauses)
    return (
        "Answer the student's question strictly using the regulation clauses "
        "below and cite the relevant section(s).\n\n"
        f"Regulation clauses:\n{context}\n\n"
        f"Student question: {question}"
    )


def generate_answer(prompt: str, clauses: list[RegulationClause]) -> str:
    """Generate a grounded answer from the prompt and retrieved clauses."""
    # Stub: replace with an LLM API call using `prompt`.
    _ = prompt
    sections_key = tuple(clause.section for clause in clauses)
    if sections_key in _STUB_RESPONSES:
        return _STUB_RESPONSES[sections_key]
    return " ".join(clause.text for clause in clauses)


def answer_question(question: str, vector_store_path: str) -> RegulationAnswer:
    """Retrieve relevant clauses and generate a grounded answer citing the section."""
    clauses = retrieve_clauses(question, vector_store_path)
    prompt = build_prompt(question, clauses)
    answer_text = generate_answer(prompt, clauses)
    cited_sections = [clause.section for clause in clauses]
    return RegulationAnswer(answer=answer_text, cited_sections=cited_sections)

