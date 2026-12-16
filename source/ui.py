"""User interface module for receiving questions and displaying answers."""

from typing import Any

import gradio as gr

from agent import AgentError, RegulationAnswer, answer_question

RTL_CSS = """
.gradio-container,
.gradio-container .message,
.gradio-container .prose,
.gradio-container textarea,
.gradio-container input {
    direction: rtl;
    text-align: right;
}
"""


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


def _extract_message_text(content: Any) -> str:
    """Extract plain text from a Gradio chat message content payload."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                parts.append(item.text)
        return "\n".join(part for part in parts if part)
    return ""


def _normalize_history(history: list[Any] | None) -> list[dict[str, str]]:
    """Convert Gradio chat history entries to OpenAI-style role/content dicts."""
    normalized: list[dict[str, str]] = []
    if not history:
        return normalized
    for item in history:
        if isinstance(item, dict):
            role = item.get("role")
            text = _extract_message_text(item.get("content"))
            if role in {"user", "assistant"} and text:
                normalized.append({"role": role, "content": text})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_msg, bot_msg = item
            if isinstance(user_msg, str) and user_msg:
                normalized.append({"role": "user", "content": user_msg})
            if isinstance(bot_msg, str) and bot_msg:
                normalized.append({"role": "assistant", "content": bot_msg})
    return normalized


def _format_markdown_answer(answer: RegulationAnswer) -> str:
    """Format a grounded answer and its cited sections (if any) as Markdown."""
    if not answer.cited_sections:
        return answer.answer
    label = "Cited Section" if len(answer.cited_sections) == 1 else "Cited Sections"
    sections = ", ".join(answer.cited_sections)
    return f"{answer.answer}\n\n---\n**{label}:** {sections}"


def create_web_ui(vector_store_path: str) -> gr.ChatInterface:
    """Build and return the Gradio ChatInterface application for Tal-Bot."""

    def respond(message: str, history: list[Any]) -> str:
        question = message.strip()
        if not question:
            return ""
        try:
            answer = answer_question(
                question,
                vector_store_path,
                history=_normalize_history(history),
            )
        except AgentError as exc:
            return f"**Error:** {exc}"
        return _format_markdown_answer(answer)

    return gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(rtl=True, scale=1),
        title="Tal-Bot - Academic Regulations Assistant",
        description="Ask questions about the official academic regulations in Hebrew or English.",
    )


def launch_web_ui(vector_store_path: str) -> None:
    """Launch the Gradio web chat interface for Tal-Bot."""
    app = create_web_ui(vector_store_path)
    app.launch(css=RTL_CSS)

