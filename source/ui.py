"""User interface module for receiving questions and displaying answers."""

from agent import AgentError, RegulationAnswer, answer_question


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


def run_chat(vector_store_path: str) -> None:
    """Run a multi-turn conversation session, maintaining history across turns."""
    print("Tal-Bot - Academic Regulations Assistant")
    history: list[dict[str, str]] = []
    try:
        while True:
            question = get_question()
            if not question:
                print("Goodbye!")
                break
            try:
                answer = answer_question(
                    question,
                    vector_store_path,
                    history=history,
                )
            except AgentError as exc:
                print(f"\nError: {exc}")
                continue
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer.answer})
            display_answer(answer)
    except KeyboardInterrupt:
        print("\nGoodbye!")

