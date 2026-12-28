"""Orchestrate the safety, ontology, retrieval, and generation steps."""

from dataclasses import dataclass
from time import perf_counter

import ollama

from src.config import (
    OLLAMA_HOST,
    SIMILARITY_THRESHOLD,
)
from src.ontology import (
    get_ontology_facts,
    load_ontology,
    map_concerns,
    requires_referral,
)
from src.prompts import build_prompt
from src.retriever import search
from src.safety import check_safety, CRISIS_RESPONSE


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

    try:
        safety_result = check_safety(message)
    except RuntimeError as error:
        trace = {"safety": {"triggered": False, "reason": "safety_check_unavailable", "similarity": None}, "detected_concepts": [], "ontology_facts": [], "chunks": [], "final_prompt": "", "model": model, "response_time_seconds": round(perf_counter() - started, 3), "ontology_enabled": ontology_enabled, "needs_clarification": False}
        return PipelineResult(
            f"The local safety check could not run: {error}",
            [],
            trace,
        )
    trace: dict[str, object] = {
        "safety": {
            "triggered": safety_result.triggered,
            "reason": safety_result.reason,
            "similarity": safety_result.similarity,
        },
        "detected_concepts": [],
        "ontology_facts": [],
        "chunks": [],
        "final_prompt": "",
        "model": model,
        "response_time_seconds": 0.0,
        "ontology_enabled": ontology_enabled,
        "needs_clarification": False,
    }

    if safety_result.triggered:
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(safety_result.response or CRISIS_RESPONSE, [], trace)

    graph = load_ontology()
    matches = map_concerns(graph, message) if ontology_enabled else []
    trace["detected_concepts"] = matches

    if ontology_enabled and len(matches) >= 1:
        top_score = float(matches[0]["score"])
        if top_score < 0.25:
            labels = [match["label"] for match in matches[:2] if match["label"]]
            if len(labels) >= 2:
                question = (
                    f"Could you clarify whether you mean {labels[0]} or {labels[1]}?"
                )
            else:
                question = "Could you clarify what result or academic issue you mean?"
            trace["needs_clarification"] = True
            trace["response_time_seconds"] = round(perf_counter() - started, 3)
            return PipelineResult(question, [], trace)

    concern_ids = [match["concern_id"] for match in matches[:1]] if ontology_enabled else []
    ontology_facts = get_ontology_facts(graph, concern_ids) if ontology_enabled else []
    trace["ontology_facts"] = ontology_facts

    for concern_id in concern_ids:
        if requires_referral(graph, concern_id):
            trace["response_time_seconds"] = round(perf_counter() - started, 3)
            return PipelineResult(CRISIS_RESPONSE, [], trace)

    concern_filter = concern_ids[0] if concern_ids else None
    try:
        chunks = search(message, concern_id=concern_filter)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(
            f"The local retrieval index is unavailable: {error}",
            [],
            trace,
        )

    trace["chunks"] = chunks
    best_score = float(chunks[0]["score"]) if chunks else -1.0
    if SIMILARITY_THRESHOLD is not None and best_score < SIMILARITY_THRESHOLD:
        answer = (
            "Reliable information was not found in the supplied KDU student handbook. "
            "I cannot safely guess an answer from this evidence."
        )
        trace["response_time_seconds"] = round(perf_counter() - started, 3)
        return PipelineResult(answer, [], trace)

    prompt = build_prompt(message, chunks, ontology_facts, history)
    trace["final_prompt"] = prompt
    try:
        response = ollama.Client(host=OLLAMA_HOST).chat(
            model=model,
            messages=[
                {"role": "system", "content": "Follow the system instructions in the final prompt exactly."},
                {"role": "user", "content": prompt},
            ],
        )
        answer = _chat_content(response)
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
