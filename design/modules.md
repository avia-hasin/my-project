# Tal-Bot — Modules Design (Scenario 1)

This architecture covers only **Scenario 1: Check an academic regulation question** from `design/scenarios.md`.

## Modules

| Module | Used In | Responsibility |
| :--- | :--- | :--- |
| **`main`** | Offline Indexing & Runtime | Loads configuration and wires `rag`, `agent`, and `ui` together to run either indexing or the live application. |
| **`rag`** | Offline Indexing & Runtime | Splits, embeds, and indexes the official student regulations with section numbers offline, and retrieves the most relevant clauses for a query at runtime. |
| **`agent`** | Runtime | Sends the student's question to `rag`, builds a grounded prompt from the retrieved clauses, and generates a clear answer citing the relevant section. |
| **`ui`** | Runtime | Receives the student's typed question and displays the assistant's grounded answer and section citation. |

## Step-by-Step Data Flow

### Offline Indexing (Setup)
- **`main` -> `rag`:** `main` loads the configuration (regulations file path, embedding settings, vector store location) and triggers indexing in `rag`.
- **Inside `rag`:** `rag` parses the official student regulations into section-based chunks with section numbers (e.g., Section 2.4, Section 10.7), generates embeddings, and saves them to the vector database.

### Runtime (Scenario 1: Check an academic regulation question)
- **`main` -> `rag`, `agent`, `ui`:** `main` initializes `rag` with the indexed regulations, connects `agent` to `rag`, connects `ui` to `agent`, and starts the application.
- **Student -> `ui` -> `agent`:** The student types a question (e.g., *"Until when can I register for a Moed B exam?"*), and `ui` forwards the text to `agent`.
- **`agent` -> `rag` -> `agent`:** `agent` sends the question to `rag`, which embeds the query, searches the vector database, and returns the most relevant regulation clauses with their section numbers (e.g., Section 10.7).
- **Inside `agent`:** `agent` passes the question and retrieved clauses to the LLM to generate a clear, concise answer grounded strictly in those clauses and citing the relevant section.
- **`agent` -> `ui` -> Student:** `agent` returns the cited answer to `ui`, which displays it to the student.
