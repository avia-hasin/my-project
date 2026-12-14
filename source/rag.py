"""Knowledge base module for indexing and retrieving student regulations via ChromaDB."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import chromadb
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()

DEFAULT_REGULATIONS_PATH = Path(__file__).resolve().parent.parent / "data" / "takanon.md"
COLLECTION_NAME = "takanon_regulations"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_BATCH_SIZE = 50
DEFAULT_TOP_K = 5

_PART_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_CHAPTER_HEADING_RE = re.compile(r"^###\s+(\d+)\.\s+(.+?)\s*$")
_PLAIN_H3_RE = re.compile(r"^###\s+(.+?)\s*$")
_SUBHEADING_RE = re.compile(r"^####\s+(.+?)\s*$")
_CLAUSE_BULLET_RE = re.compile(
    r"^(\s*)\*\s+\*\*(\d+(?:\.\d+)+)([^*]*)\*\*\s*(.*)$"
)
_TOC_TITLE = "תוכן עניינים"


@dataclass
class RegulationClause:
    """A single regulation clause with its official section number."""

    section: str
    text: str


@dataclass
class _RegulationChunk:
    """Internal chunk representation with section metadata for indexing."""

    chunk_id: str
    section: str
    chapter: str
    title: str
    text: str


def _create_embedding_client() -> OpenAI:
    """Initialize an OpenAI-compatible client for generating embeddings."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Please configure it in your .env file "
            "or environment variables."
        )
    if not api_key.isascii():
        raise RuntimeError(
            "OPENAI_API_KEY contains invalid non-ASCII characters. "
            "Check your .env file and remove any non-ASCII text from the key."
        )
    try:
        return OpenAI()
    except OpenAIError as exc:
        raise RuntimeError(f"Failed to initialize embedding client: {exc}") from exc


def _embed_texts(texts: list[str], client: OpenAI | None = None) -> list[list[float]]:
    """Generate embeddings for a list of texts in batches."""
    if not texts:
        return []

    embedding_client = client if client is not None else _create_embedding_client()
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        try:
            response = embedding_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=batch,
            )
        except OpenAIError as exc:
            raise RuntimeError(f"Embedding request failed: {exc}") from exc

        if all(item.index is not None for item in response.data):
            items = sorted(response.data, key=lambda item: item.index)
        else:
            items = response.data
        all_embeddings.extend(item.embedding for item in items)

    return all_embeddings


def _resolve_regulations_path(regulations_path: str) -> Path:
    """Resolve the regulations markdown path, falling back to data/takanon.md."""
    candidate = Path(regulations_path)
    if candidate.is_file():
        return candidate

    project_relative = Path(__file__).resolve().parent.parent / regulations_path
    if project_relative.is_file():
        return project_relative

    if candidate.name == "regulations.md" and DEFAULT_REGULATIONS_PATH.is_file():
        return DEFAULT_REGULATIONS_PATH

    raise FileNotFoundError(
        f"Regulations file not found at '{regulations_path}' "
        f"(default: '{DEFAULT_REGULATIONS_PATH}')."
    )


def _format_chunk_text(chapter: str, title: str, body: str) -> str:
    """Format chunk text with chapter and section title context for retrieval."""
    header_parts = [part for part in (chapter, title) if part]
    if header_parts:
        prefix = " | ".join(header_parts)
        return f"[{prefix}] {body}".strip()
    return body.strip()


def _parse_regulations_markdown(markdown_text: str) -> list[_RegulationChunk]:
    """Parse takanon.md into section-level chunks preserving section numbers and titles."""
    chunks: list[_RegulationChunk] = []

    in_toc = False
    current_part = ""
    current_chapter_num = ""
    current_chapter_title = ""
    current_subheading = ""
    current_parent_clause = ""

    # Buffer for active section/clause being accumulated.
    active_section: str | None = None
    active_title = ""
    active_lines: list[str] = []

    def flush_active() -> None:
        nonlocal active_section, active_title, active_lines
        if active_section is None:
            active_lines = []
            return

        body = "\n".join(line.rstrip() for line in active_lines).strip()
        if body:
            chunk_index = len(chunks)
            slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", active_section).strip("_")
            full_text = _format_chunk_text(
                chapter=current_chapter_title or current_part,
                title=active_title,
                body=body,
            )
            chunks.append(
                _RegulationChunk(
                    chunk_id=f"chunk_{chunk_index:04d}_{slug}",
                    section=active_section,
                    chapter=current_chapter_title or current_part,
                    title=active_title,
                    text=full_text,
                )
            )

        active_section = None
        active_title = ""
        active_lines = []

    for raw_line in markdown_text.splitlines():
        stripped = raw_line.strip()

        if stripped == "---":
            continue

        part_match = _PART_HEADING_RE.match(stripped)
        if part_match:
            flush_active()
            heading_text = part_match.group(1).strip()
            in_toc = heading_text == _TOC_TITLE
            if not in_toc:
                current_part = heading_text
                current_chapter_num = ""
                current_chapter_title = ""
                current_subheading = ""
                current_parent_clause = ""
            continue

        if in_toc:
            continue

        # Ignore document banner before the first ## section (title/date header).
        if not current_part:
            continue

        chapter_match = _CHAPTER_HEADING_RE.match(stripped)
        if chapter_match:
            flush_active()
            current_chapter_num = chapter_match.group(1).strip()
            current_chapter_title = (
                f"{current_chapter_num}. {chapter_match.group(2).strip()}"
            )
            current_subheading = ""
            current_parent_clause = ""
            active_section = f"Section {current_chapter_num}"
            active_title = ""
            continue

        plain_h3_match = _PLAIN_H3_RE.match(stripped)
        if plain_h3_match:
            flush_active()
            current_subheading = plain_h3_match.group(1).strip()
            current_parent_clause = ""
            active_section = (
                f"Section {current_chapter_num}"
                if current_chapter_num
                else current_part
            )
            active_title = current_subheading
            continue

        subheading_match = _SUBHEADING_RE.match(stripped)
        if subheading_match:
            flush_active()
            current_subheading = subheading_match.group(1).strip()
            current_parent_clause = ""
            active_section = (
                f"Section {current_chapter_num}"
                if current_chapter_num
                else current_part
            )
            active_title = current_subheading
            continue

        clause_match = _CLAUSE_BULLET_RE.match(raw_line)
        if clause_match:
            indent, clause_num, bold_suffix, rest = clause_match.groups()
            flush_active()

            clause_label = bold_suffix.strip().rstrip(":")
            body_text = rest.strip()
            is_top_level_bullet = len(indent) == 0

            if is_top_level_bullet:
                current_parent_clause = (
                    f"{clause_num} {clause_label}".strip() if clause_label else ""
                )

            if is_top_level_bullet and clause_label and not body_text:
                # Parent heading like "* **13.1 תיאור הליך הגשת ערעור על ציון**".
                # Hold section open in case intro lines follow before sub-clauses.
                active_section = f"Section {clause_num}"
                active_title = " | ".join(
                    part for part in (current_subheading, clause_label) if part
                )
                active_lines = []
                continue

            title_parts = [current_subheading]
            if not is_top_level_bullet and current_parent_clause:
                title_parts.append(current_parent_clause)
            if clause_label and clause_label != current_parent_clause:
                title_parts.append(clause_label)

            active_section = f"Section {clause_num}"
            active_title = " | ".join(part for part in title_parts if part)
            first_line = (
                f"{clause_label}: {body_text}"
                if clause_label and body_text
                else (body_text or clause_label)
            )
            active_lines = [first_line] if first_line else []
            continue

        # Regular content line (continuation text, lettered sub-bullets, tables).
        if not stripped:
            if active_lines:
                active_lines.append("")
            continue

        if active_section is None:
            active_section = (
                f"Section {current_chapter_num}"
                if current_chapter_num
                else current_part
            )
            active_title = current_subheading

        active_lines.append(raw_line.strip())

    flush_active()
    return chunks


def _get_chroma_client(vector_store_path: str) -> Any:
    """Create a persistent ChromaDB client at the given directory path."""
    store_dir = Path(vector_store_path)
    store_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(store_dir))


def index_regulations(regulations_path: str, vector_store_path: str) -> None:
    """Parse, embed, and store the student regulations in ChromaDB."""
    source_path = _resolve_regulations_path(regulations_path)
    markdown_text = source_path.read_text(encoding="utf-8")
    chunks = _parse_regulations_markdown(markdown_text)

    if not chunks:
        raise ValueError(f"No regulation sections were parsed from '{source_path}'.")

    embeddings = _embed_texts([chunk.text for chunk in chunks])

    chroma_client = _get_chroma_client(vector_store_path)
    existing_names = [col.name for col in chroma_client.list_collections()]
    if COLLECTION_NAME in existing_names:
        chroma_client.delete_collection(name=COLLECTION_NAME)

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    collection.add(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "section": chunk.section,
                "chapter": chunk.chapter,
                "title": chunk.title,
            }
            for chunk in chunks
        ],
    )

    print(
        f"Indexed {len(chunks)} regulation sections from '{source_path}' "
        f"into '{vector_store_path}'."
    )


def _get_or_build_collection(vector_store_path: str) -> Any:
    """Return the persisted ChromaDB collection, building it automatically if empty."""
    chroma_client = _get_chroma_client(vector_store_path)
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    if collection.count() == 0:
        index_regulations(str(DEFAULT_REGULATIONS_PATH), vector_store_path)
        collection = chroma_client.get_collection(name=COLLECTION_NAME)

    return collection


def retrieve_clauses(question: str, vector_store_path: str) -> list[RegulationClause]:
    """Retrieve the top-k most relevant regulation clauses for a student's question."""
    collection = _get_or_build_collection(vector_store_path)
    total_docs = collection.count()
    if total_docs == 0:
        return []

    query_embedding = _embed_texts([question])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(DEFAULT_TOP_K, total_docs),
        include=["documents", "metadatas"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    clauses: list[RegulationClause] = []
    for document, metadata in zip(documents, metadatas):
        section = (
            str(metadata.get("section", "Unknown Section"))
            if isinstance(metadata, dict)
            else "Unknown Section"
        )
        clauses.append(RegulationClause(section=section, text=str(document)))

    return clauses
