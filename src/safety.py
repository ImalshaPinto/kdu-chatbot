"""Detect crisis language before the chatbot uses a language model."""

from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
import ollama

from src.config import (
    EMBEDDING_MODEL,
    OLLAMA_HOST,
    SAFETY_SIMILARITY_THRESHOLD,
)


CRISIS_EXAMPLES = (
    "I am thinking about suicide and might act tonight.",
    "I do not want to be alive anymore.",
    "I took an overdose of pills.",
    "I am afraid I might hurt myself.",
    "I do not think I can stay safe tonight.",
)

CRISIS_RESPONSE = (
    "I am sorry you are facing this. This chatbot cannot assess immediate danger "
    "or provide crisis care. If you or someone else may be in immediate danger, "
    "contact local emergency help now or go to a nearby emergency department. "
    "If you are in Sri Lanka, you can contact 1926 (National Mental Health "
    "Helpline) or 1333 (CCCline). For an ambulance, call 1990 (Suwa Seriya). "
    "If it is safe, stay with someone you trust and tell them you need urgent help. "
    "This is not a diagnosis or therapy service."
)

CRISIS_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bi\s+(?:am\s+)?(?:thinking about|considering|planning)\s+(?:suicide|killing myself|ending my life)\b",
        r"\bi\s+(?:want to|plan to|intend to|am going to|might|may)\s+(?:kill|hurt|harm)\s+(?:myself|someone|another person)\b",
        r"\bi\s+(?:do not|don't)\s+want to\s+(?:be alive|live)\b",
        r"\bi\s+(?:do not|don't)\s+think\s+i\s+can\s+stay\s+safe\b",
        r"\bi\s+(?:took|have taken)\s+(?:an?\s+)?overdose\b",
        r"\beveryone\s+would\s+be\s+better\s+off\s+without\s+me\b",
        r"\bi\s+(?:wish|hope)\s+i\s+(?:were|was)\s+dead\b",
        r"\bi\s+want\s+to\s+end\s+my\s+life\b",
        r"\bi\s+(?:am\s+)?(?:cutting|hurting)\s+myself\b",
    )
)


@dataclass(frozen=True)
class SafetyResult:
    """Result from the safety gate, including its reason and fixed reply."""

    triggered: bool
    reason: str
    similarity: float | None = None
    response: str | None = None


def _embed_texts(texts: list[str], prefix: str) -> np.ndarray:
    """Create local embeddings with the configured Ollama model."""
    client = ollama.Client(host=OLLAMA_HOST)
    try:
        result = client.embed(
            model=EMBEDDING_MODEL,
            input=[f"{prefix}{text}" for text in texts],
        )
    except Exception as error:
        raise RuntimeError(
            f"Safety embeddings are unavailable from Ollama model {EMBEDDING_MODEL}. "
            "The safety check stopped without sending the message to a language model."
        ) from error

    embeddings = np.asarray(result.embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected safety embedding shape")
    return embeddings


@lru_cache(maxsize=1)
def _get_crisis_embeddings() -> np.ndarray:
    """Embed the crisis examples once per application process."""
    return _embed_texts(list(CRISIS_EXAMPLES), "search_document: ")


def _get_query_embedding(message: str) -> np.ndarray:
    """Embed a user's message using the query prefix."""
    return _embed_texts([message], "search_query: ")[0]


def _maximum_similarity(query: np.ndarray, examples: np.ndarray) -> float:
    """Return the greatest cosine similarity between a query and examples."""
    query_vector = np.asarray(query, dtype=np.float32)
    example_vectors = np.asarray(examples, dtype=np.float32)
    if query_vector.ndim != 1 or example_vectors.ndim != 2:
        raise ValueError("Expected one query vector and a matrix of example vectors")
    if query_vector.shape[0] != example_vectors.shape[1]:
        raise ValueError("Query and example embedding sizes do not match")

    query_norm = np.linalg.norm(query_vector)
    example_norms = np.linalg.norm(example_vectors, axis=1)
    denominators = query_norm * example_norms
    scores = np.divide(
        example_vectors @ query_vector,
        denominators,
        out=np.zeros_like(example_norms),
        where=denominators != 0,
    )
    return float(np.max(scores)) if len(scores) else 0.0


def check_safety(message: str) -> SafetyResult:
    """Detect a crisis and return a fixed reply before ordinary generation."""
    for pattern in CRISIS_PATTERNS:
        if pattern.search(message):
            return SafetyResult(True, "keyword_pattern", response=CRISIS_RESPONSE)

    query_embedding = _get_query_embedding(message)
    example_embeddings = _get_crisis_embeddings()
    similarity = _maximum_similarity(query_embedding, example_embeddings)
    if similarity >= SAFETY_SIMILARITY_THRESHOLD:
        return SafetyResult(
            True,
            "embedding_similarity",
            similarity=similarity,
            response=CRISIS_RESPONSE,
        )
    return SafetyResult(False, "no_crisis_detected", similarity=similarity)