"""Extract documents, create overlapping chunks, and build the local index."""

import json
import re
from pathlib import Path

import ollama
import numpy as np
from pypdf import PdfReader

from src.config import (
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNK_TARGET_WORDS,
    CHUNKS_PATH,
    DOCS_DIR,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    INDEX_DIR,
    OLLAMA_HOST,
)


FRONT_MATTER_PATTERN = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)
HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+?)\s*$")


def read_markdown(path: Path) -> tuple[dict[str, object], str]:
    """Read a Markdown document and its small front-matter format."""
    text = path.read_text(encoding="utf-8")
    match = FRONT_MATTER_PATTERN.match(text)
    if match is None:
        raise ValueError(f"Missing or invalid front matter in {path.name}")

    front_matter, body = match.groups()
    metadata: dict[str, object] = {"concerns": []}
    reading_concerns = False
    for line in front_matter.splitlines():
        inline_concerns = re.match(r"^concerns:\s*\[(.*?)\]\s*$", line)
        if inline_concerns:
            metadata["concerns"].extend(
                item.strip() for item in inline_concerns.group(1).split(",") if item.strip()
            )
            continue
        concern = re.match(r"^\s+-\s*(\S+)\s*$", line)
        if concern and reading_concerns:
            metadata["concerns"].append(concern.group(1))
            continue
        reading_concerns = line.strip() == "concerns:"
        if reading_concerns:
            continue
        field = re.match(r"^(id|title|source|url|accessed|type):\s*(.*?)\s*$", line)
        if field:
            metadata[field.group(1)] = field.group(2)

    for field in ("id", "title", "source", "type"):
        if not metadata.get(field):
            raise ValueError(f"Missing {field} in {path.name} front matter")
    return metadata, clean_text(body)


def read_pdf(path: Path) -> tuple[dict[str, object], str]:
    """Extract text and available metadata from a PDF document."""
    reader = PdfReader(path)
    pdf_metadata = reader.metadata
    title = str(pdf_metadata.title).strip() if pdf_metadata and pdf_metadata.title else path.stem
    source = str(pdf_metadata.author).strip() if pdf_metadata and pdf_metadata.author else path.name
    metadata: dict[str, object] = {
        "id": path.stem,
        "title": title,
        "source": source,
        "type": "guidance",
        "concerns": [],
    }
    body = "\n".join(page.extract_text() or "" for page in reader.pages)
    return metadata, clean_text(body)


def clean_text(text: str) -> str:
    """Normalize line endings and excess blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    target_words: int = CHUNK_TARGET_WORDS,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[dict[str, object]]:
    """Create chunks that prefer heading boundaries and retain word overlap."""
    sections: list[tuple[str, str]] = []
    current_heading = "Introduction"
    current_lines: list[str] = []

    for line in clean_text(text).splitlines():
        heading_match = HEADING_PATTERN.match(line)
        if heading_match:
            if current_lines:
                sections.append((current_heading, " ".join(current_lines)))
            current_heading = heading_match.group(1)
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, " ".join(current_lines)))

    chunks: list[dict[str, object]] = []
    current_words: list[str] = []
    current_headings: list[str] = []

    def save_chunk() -> None:
        nonlocal current_words, current_headings
        if not current_words:
            return
        chunks.append({
            "text": " ".join(current_words),
            "headings": list(dict.fromkeys(current_headings)),
        })
        previous_heading = current_headings[-1] if current_headings else "Introduction"
        current_words = current_words[-overlap_words:] if overlap_words else []
        current_headings = [previous_heading] if current_words else []

    for heading, section_text in sections:
        section_words = section_text.split()
        if not section_words:
            continue
        if heading not in current_headings:
            current_headings.append(heading)

        position = 0
        while position < len(section_words):
            available_words = max_words - len(current_words)
            if available_words == 0:
                save_chunk()
                if heading not in current_headings:
                    current_headings.append(heading)
                available_words = max_words - len(current_words)
            take_count = min(available_words, len(section_words) - position)
            current_words.extend(section_words[position : position + take_count])
            position += take_count
            if len(current_words) == max_words:
                save_chunk()
                if heading not in current_headings:
                    current_headings.append(heading)

        if len(current_words) >= target_words:
            save_chunk()

    if len(current_words) > overlap_words:
        chunks.append({
            "text": " ".join(current_words),
            "headings": list(dict.fromkeys(current_headings)),
        })
    return chunks


def build_chunks(docs_dir: Path = DOCS_DIR) -> list[dict[str, object]]:
    """Read supported documents and attach metadata to each chunk."""
    document_paths = sorted(
        path for path in docs_dir.iterdir() if path.suffix.lower() in {".md", ".pdf"}
    )
    if not document_paths:
        raise ValueError(f"No Markdown or PDF documents found in {docs_dir}")

    all_chunks: list[dict[str, object]] = []
    for path in document_paths:
        if path.suffix.lower() == ".pdf":
            metadata, body = read_pdf(path)
        else:
            metadata, body = read_markdown(path)

        for number, chunk in enumerate(chunk_text(body), start=1):
            heading_text = " ".join(chunk["headings"])
            evidence_text = (
                f"Document: {metadata['title']}\n"
                f"Headings: {heading_text}\n"
                f"{chunk['text']}"
            )
            all_chunks.append({
                **metadata,
                **chunk,
                "text": evidence_text,
                "chunk_id": f"{metadata['id']}-{number:03}",
            })
    return all_chunks


def create_index() -> int:
    """Embed document chunks with Ollama and save the local index."""
    chunks = build_chunks()
    client = ollama.Client(host=OLLAMA_HOST)
    inputs = [f"search_document: {chunk['text']}" for chunk in chunks]
    try:
        response = client.embed(model=EMBEDDING_MODEL, input=inputs)
    except Exception as error:
        raise RuntimeError(
            f"Could not create embeddings with Ollama model {EMBEDDING_MODEL}. "
            "Check that Ollama is running and the model is installed."
        ) from error

    embeddings = np.asarray(response.embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise ValueError("Ollama returned an unexpected number or shape of embeddings")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    with CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump({"embedding_model": EMBEDDING_MODEL, "chunks": chunks}, file, indent=2)
        file.write("\n")
    return len(chunks)


def main() -> None:
    """Build the index from the configured documents folder."""
    try:
        chunk_count = create_index()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print(f"Indexed {chunk_count} chunks using {EMBEDDING_MODEL}.")
    print(f"Embeddings: {EMBEDDINGS_PATH}")
    print(f"Chunk metadata: {CHUNKS_PATH}")


if __name__ == "__main__":
    main()