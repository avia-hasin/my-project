"""User interface module for receiving questions and displaying answers."""

from agent import RegulationAnswer


def get_question() -> str:
    """Receive and return a regulation question typed by the student."""
    pass


def display_answer(answer: RegulationAnswer) -> None:
    """Display the grounded answer and its cited sections to the student."""
    pass
