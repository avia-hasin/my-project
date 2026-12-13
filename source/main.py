"""Application entry point that wires the rag, agent, and ui modules together."""

import argparse
import os

from agent import answer_question
from rag import index_regulations
from ui import display_answer, get_question

DEFAULT_REGULATIONS_PATH = "data/regulations.md"
DEFAULT_VECTOR_STORE_PATH = "data/vector_store"


def run_indexing(regulations_path: str, vector_store_path: str) -> None:
    """Run offline indexing of the official student regulations."""
    index_regulations(regulations_path, vector_store_path)


def run_app(vector_store_path: str) -> None:
    """Run the live application loop connecting ui, agent, and rag."""
    print("Tal-Bot - Academic Regulations Assistant")
    try:
        while True:
            question = get_question()
            if not question:
                print("Goodbye!")
                break
            answer = answer_question(question, vector_store_path)
            display_answer(answer)
    except KeyboardInterrupt:
        print("\nGoodbye!")


def main() -> None:
    """Entry point that loads settings and runs indexing or the live app."""
    parser = argparse.ArgumentParser(
        description="Tal-Bot - Academic Regulations Assistant"
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Run offline indexing of the official student regulations.",
    )
    parser.add_argument(
        "--regulations-path",
        default=os.getenv("REGULATIONS_PATH", DEFAULT_REGULATIONS_PATH),
        help="Path to the official student regulations file.",
    )
    parser.add_argument(
        "--vector-store-path",
        default=os.getenv("VECTOR_STORE_PATH", DEFAULT_VECTOR_STORE_PATH),
        help="Path to the vector store directory.",
    )
    args = parser.parse_args()

    if args.index:
        run_indexing(args.regulations_path, args.vector_store_path)
    else:
        run_app(args.vector_store_path)


if __name__ == "__main__":
    main()

