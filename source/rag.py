"""Knowledge base module for indexing and retrieving student regulations."""

from dataclasses import dataclass


@dataclass
class RegulationClause:
    """A single regulation clause with its official section number."""

    section: str
    text: str


# Hardcoded stub clauses covering Scenario 1 from design/scenarios.md.
_STUB_CLAUSES: dict[str, list[RegulationClause]] = {
    "kodesh": [
        RegulationClause(
            section="Section 2.4",
            text="The minimum passing grade in Kodesh studies is 65.",
        ),
    ],
    "moed_b": [
        RegulationClause(
            section="Section 10.7",
            text=(
                "Registration for Moed B is done via Lev-Net up to 7 days "
                "before the exam date (not including the day of the exam)."
            ),
        ),
    ],
    "late_exam": [
        RegulationClause(
            section="Section 10.20",
            text=(
                "A student who arrives less than 30 minutes late to an exam "
                "may enter and take it, without receiving extra time to "
                "compensate for the delay."
            ),
        ),
    ],
    "retake_course": [
        RegulationClause(
            section="Section 7.5",
            text=(
                "A student who fails a mandatory course must retake it at the "
                "nearest opportunity."
            ),
        ),
        RegulationClause(
            section="Section 8.1",
            text=(
                "A student can only register for a course twice; failing it a "
                "second time prevents getting a degree in that department "
                "without special committee approval."
            ),
        ),
    ],
}


def index_regulations(regulations_path: str, vector_store_path: str) -> None:
    """Parse, embed, and store the student regulations in the vector database."""
    # Stub: replace with regulation parsing, embedding generation, and vector DB writes.
    print(
        f"[Stub] Indexed regulations from '{regulations_path}' "
        f"into '{vector_store_path}'."
    )


def retrieve_clauses(question: str, vector_store_path: str) -> list[RegulationClause]:
    """Retrieve the most relevant regulation clauses for a student's question."""
    # Stub: replace with query embedding and vector store similarity search.
    _ = vector_store_path
    normalized = question.lower()

    if any(keyword in normalized for keyword in ("kodesh", "torah", "passing grade")):
        return list(_STUB_CLAUSES["kodesh"])
    if any(keyword in normalized for keyword in ("late", "minutes")):
        return list(_STUB_CLAUSES["late_exam"])
    if any(keyword in normalized for keyword in ("retake", "fail", "mandatory")):
        return list(_STUB_CLAUSES["retake_course"])
    return list(_STUB_CLAUSES["moed_b"])

