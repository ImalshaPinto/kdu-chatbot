"""Search the local embedding index by cosine similarity."""

import argparse
import json

import ollama
import numpy as np
import re

from src.config import (
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    OLLAMA_HOST,
    TOP_K,
)


def load_index() -> tuple[np.ndarray, list[dict[str, object]]]:
    """Load embeddings and their matching chunk metadata."""
    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)
    chunks = saved_data["chunks"]
    if embeddings.ndim != 2 or len(embeddings) != len(chunks):
        raise ValueError("The embedding matrix and chunk metadata do not match")
    return embeddings.astype(np.float32, copy=False), chunks


def rank_chunks(
    query_embedding: np.ndarray,
    embeddings: np.ndarray,
    chunks: list[dict[str, object]],
    top_k: int = TOP_K,
    concern_id: str | None = None,
    query_text: str = "",
    boost_document_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    """Return the highest cosine-similarity chunks, optionally filtered."""
    query_vector = np.asarray(query_embedding, dtype=np.float32)
    matrix = np.asarray(embeddings, dtype=np.float32)
    if query_vector.ndim != 1 or matrix.ndim != 2:
        raise ValueError("Expected a one-dimensional query and a two-dimensional index")
    if matrix.shape[0] != len(chunks) or matrix.shape[1] != query_vector.shape[0]:
        raise ValueError("The query, embeddings, and chunk metadata do not match")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    # Ontology is a boost, never an exclusion filter.
    candidate_indices = np.arange(len(chunks))

    candidate_embeddings = matrix[candidate_indices]
    query_norm = np.linalg.norm(query_vector)
    row_norms = np.linalg.norm(candidate_embeddings, axis=1)
    denominators = row_norms * query_norm
    dot_products = candidate_embeddings @ query_vector
    embedding_scores = np.divide(
        dot_products,
        denominators,
        out=np.zeros_like(dot_products),
        where=denominators != 0,
    )

    stop_words = {"a", "an", "and", "are", "at", "can", "do", "for", "if", "in", "is", "it", "my", "of", "the", "to", "what", "with"}
    query_terms = [
        term for term in re.findall(r"[a-z0-9]+", query_text.lower())
        if term not in stop_words and len(term) > 1
    ]

    keyword_scores = np.zeros(len(candidate_indices), dtype=np.float32)
    if query_terms:
        for position, chunk_index in enumerate(candidate_indices):
            text = str(chunks[int(chunk_index)].get("text", "")).lower()
            matched = sum(1 for term in query_terms if term in text)
            keyword_scores[position] = matched / len(query_terms)

    ontology_boost = np.zeros(len(candidate_indices), dtype=np.float32)
    boost_document_ids = boost_document_ids or set()
    for position, chunk_index in enumerate(candidate_indices):
        chunk = chunks[int(chunk_index)]
        if concern_id and concern_id in chunk.get("concerns", []):
            ontology_boost[position] += 0.12
        if str(chunk.get("id", "")) in boost_document_ids:
            ontology_boost[position] += 0.10

    scores = 0.75 * embedding_scores + 0.25 * keyword_scores + ontology_boost
    ranked_positions = np.argsort(-scores, kind="stable")[:top_k]

    results: list[dict[str, object]] = []
    for position in ranked_positions:
        chunk_index = int(candidate_indices[position])
        results.append({**chunks[chunk_index], "score": float(scores[position])})
    return results


def embed_query(query: str) -> np.ndarray:
    """Embed one query using the retrieval prefix required by the model."""
    client = ollama.Client(host=OLLAMA_HOST)
    try:
        response = client.embed(
            model=EMBEDDING_MODEL,
            input=f"search_query: {query}",
        )
    except Exception as error:
        raise RuntimeError(
            f"Could not embed the query with Ollama model {EMBEDDING_MODEL}. "
            "Check that Ollama is running and the model is installed."
        ) from error
    return np.asarray(response.embeddings[0], dtype=np.float32)


def search(
    query: str,
    top_k: int = TOP_K,
    concern_id: str | None = None,
    boost_document_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    """Embed a query and rank chunks from the saved index."""
    embeddings, chunks = load_index()
    return rank_chunks(
        embed_query(query),
        embeddings,
        chunks,
        top_k,
        concern_id,
        query_text=query,
        boost_document_ids=boost_document_ids,
    )


def main() -> None:
    """Print the best matching chunks for a command-line query."""
    parser = argparse.ArgumentParser(description="Search the local counselling document index")
    parser.add_argument("query", nargs="+", help="Words to search for")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Number of results to show")
    parser.add_argument("--concern", help="Only search chunks tagged with this concern ID")
    arguments = parser.parse_args()

    try:
        results = search(" ".join(arguments.query), arguments.top_k, arguments.concern)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(str(error)) from error

    if not results:
        print("No matching chunks found.")
        return
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. score={result['score']:.4f} "
            f"document={result['id']} chunk={result['chunk_id']}"
        )
        print(f"   title: {result['title']}")
        print(f"   concerns: {', '.join(result['concerns'])}")
        print(f"   {str(result['text'])[:500].strip()}\n")


if __name__ == "__main__":
    main()