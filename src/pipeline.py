"""Orchestrate the safety, ontology, retrieval, and generation steps."""

from dataclasses import dataclass
import re
from time import perf_counter

import ollama

from src.config import (
    OLLAMA_HOST,
    SIMILARITY_THRESHOLD,
)
from src.ontology import (
    get_ontology_facts,
    get_recommended_helplines,
    get_related_document_ids,
    load_ontology,
    map_concerns,
    requires_referral,
)
from src.prompts import build_prompt
from src.retriever import search
from src.safety import check_safety, CRISIS_RESPONSE


VAGUE_PATTERNS = (
    r"\bdon'?t know what to do\b",
    r"\b(problem|issue|confused) (with|about) (my )?results\b",
    r"^\s*(i )?(need|want) help\W*$",
)
CLARIFY_QUESTION = (
    "I can help. Could you clarify what this is about: exams or results, attendance, "
    "stress, or information about KDU?"
)


def select_chunks(
    ranked: list[dict[str, object]], linked_document_ids: list[str]
) -> list[dict[str, object]]:
    """Pick the evidence: ontology-linked chunks first, then close embedding matches."""
    chosen: list[dict[str, object]] = []
    for document_id in linked_document_ids:
        chosen.extend([c for c in ranked if c["id"] == document_id][:2])
    best = float(ranked[0]["score"]) if ranked else 0.0
    for chunk in ranked:
        if len(chosen) >= max(4, 2 * len(linked_document_ids)):
            break
        close = float(chunk["score"]) >= max(best - 0.10, SIMILARITY_THRESHOLD or 0.0)
        if close and chunk not in chosen:
            chosen.append(chunk)
    return chosen


@dataclass
class PipelineResult:
    """A user-facing answer and trace for the current pipeline run."""

    answer: str
    sources: list[dict[str, object]]
    trace: dict[str, object]


def _chat_content(response: object) -> str:
    """Read content from common Ollama response shapes."""
    message = getattr(response, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content:
            return str(content).strip()
    if isinstance(response, dict):
        message = response.get("message", {})
        if isinstance(message, dict) and message.get("content"):
            return str(message["content"]).strip()
    raise RuntimeError("Ollama returned an empty or unexpected chat response")


def run_pipeline(
    message: str,
    history: list[dict[str, str]] | None = None,
    ontology_enabled: bool = True,
    model: str = "llama3.2:latest",
) -> PipelineResult:
    """Run the safety-first pipeline and return an answer plus UI trace."""
    started = perf_counter()
    history = history or []

    trace: dict[str, object] = {
        "safety": {"triggered": False, "reason": "", "similarity": None},
        "detected_concepts": [],
        "ontology_facts": [],
        "chunks": [],
        "final_prompt": "",
        "model": model,
        "response_time_seconds": 0.0,
        "ontology_enabled": ontology_enabled,
        "needs_clarification": False,
        "referral_decision": False,
        "ontology_expanded_document_ids": [],
    }

    try:
        safety_result = check_safety(message)
    except RuntimeError as error:
        trace["safety"] = {"triggered": False, "reason": "safety_check_unavailable", "similarity": None}
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(
            f"The local safety check could not run: {error} If you are in danger or need "
            "someone now, call 1926 or 1333, or 1990 for an ambulance.",
            [],
            trace,
        )
    trace["safety"] = {
        "triggered": safety_result.triggered,
        "reason": safety_result.reason,
        "similarity": safety_result.similarity,
    }

    if safety_result.triggered:
        trace["referral_decision"] = True
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(safety_result.response or CRISIS_RESPONSE, [], trace)

    graph = load_ontology() if ontology_enabled else None
    matches = map_concerns(graph, message) if ontology_enabled and graph is not None else []
    trace["detected_concepts"] = matches

    concern_ids = [match["concern_id"] for match in matches]

    # requiresReferral: the ontology can route to the fixed crisis reply.
    if graph is not None and any(requires_referral(graph, c) for c in concern_ids):
        trace["referral_decision"] = True
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(CRISIS_RESPONSE, [], trace)

    if not concern_ids and any(re.search(p, message.lower()) for p in VAGUE_PATTERNS):
        trace["needs_clarification"] = True
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(CLARIFY_QUESTION, [], trace)

    ontology_facts = get_ontology_facts(graph, concern_ids) if graph is not None else []
    linked_ids = get_related_document_ids(graph, concern_ids) if graph is not None else []
    helplines = get_recommended_helplines(graph, concern_ids) if graph is not None else []
    trace["ontology_facts"] = ontology_facts
    trace["ontology_expanded_document_ids"] = linked_ids
    trace["referral_decision"] = bool(helplines)

    try:
        ranked = search(message, top_k=100)  # same scoring with ontology ON and OFF
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(f"The local retrieval index is unavailable: {error}", [], trace)

    best_score = float(ranked[0]["score"]) if ranked else -1.0
    weak = SIMILARITY_THRESHOLD is not None and best_score < SIMILARITY_THRESHOLD
    if weak and not linked_ids:
        trace["chunks"] = ranked[:5]
        answer = (
            "Reliable information was not found in the supplied KDU student handbook. "
            "I cannot safely guess an answer from this evidence."
        )
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(answer, [], trace)

    chunks = select_chunks(ranked, linked_ids)
    trace["chunks"] = chunks

    prompt = build_prompt(message, chunks, ontology_facts, history)
    trace["final_prompt"] = prompt
    try:
        response = ollama.Client(host=OLLAMA_HOST).chat(
            model=model,
            options={"temperature": 0},
            messages=[
                {"role": "system", "content": "Follow the system instructions in the final prompt exactly."},
                {"role": "user", "content": prompt},
            ],
        )
        answer = _chat_content(response)
        if helplines:
            answer += (
                "\n\nIf this stress continues, you can call these national helplines "
                "(not KDU services): " + ", ".join(helplines) + "."
            )
    except Exception as error:
        answer = (
            f"Ollama could not generate a response with model {model}. "
            "Start Ollama and confirm the model is available."
        )

    trace["response_time_seconds"] = round(perf_counter() - started, 3)
    sources = []
    seen: set[str] = set()
    for chunk in chunks:
        document_id = str(chunk["id"])
        if document_id not in seen:
            seen.add(document_id)
            sources.append({
                "document_id": document_id,
                "title": chunk["title"],
                "source": chunk["source"],
                "chunk_ids": [str(chunk["chunk_id"])],
            })
        else:
            for source in sources:
                if source["document_id"] == document_id:
                    source["chunk_ids"].append(str(chunk["chunk_id"]))
                    break

    return PipelineResult(answer, sources, trace)
