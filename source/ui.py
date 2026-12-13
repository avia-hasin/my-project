"""User interface module for receiving questions and displaying answers."""

from agent import RegulationAnswer


def get_question() -> str:
    """Receive and return a regulation question typed by the student."""
    try:
        return input("\nAsk a regulation question (press Enter to exit): ").strip()
    except EOFError:
        return ""


def display_answer(answer: RegulationAnswer) -> None:
    """Display the grounded answer and its cited sections to the student."""
    label = "Cited Section" if len(answer.cited_sections) == 1 else "Cited Sections"
    sections = ", ".join(answer.cited_sections) if answer.cited_sections else "None"
    print(f"\nAnswer: {answer.answer}")
    print(f"{label}: {sections}")

