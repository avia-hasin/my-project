"""Knowledge base module for indexing and retrieving student regulations."""

from dataclasses import dataclass


@dataclass
class RegulationClause:
    """A single regulation clause with its official section number."""

    section: str
    text: str


def index_regulations(regulations_path: str, vector_store_path: str) -> None:
    """Parse, embed, and store the student regulations in the vector database."""
    pass


def retrieve_clauses(question: str, vector_store_path: str) -> list[RegulationClause]:
    """Retrieve the most relevant regulation clauses for a student's question."""
    pass
