"""Agent module for answering student regulation questions with citations."""

from dataclasses import dataclass


@dataclass
class RegulationAnswer:
    """A grounded regulation answer together with its cited section numbers."""

    answer: str
    cited_sections: list[str]


def answer_question(question: str, vector_store_path: str) -> RegulationAnswer:
    """Retrieve relevant clauses and generate a grounded answer citing the section."""
    pass
