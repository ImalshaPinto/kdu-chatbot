"""Tests for document ingestion and local vector ranking."""

import numpy as np

from src.ingest import build_chunks, chunk_text, read_markdown
from src.retriever import rank_chunks
from src.config import DOCS_DIR


def test_markdown_front_matter_is_kept_as_chunk_metadata() -> None:
    """The document ID and concern tags remain attached to its chunks."""
    path = DOCS_DIR / "student_handbook.md"
    metadata, body = read_markdown(path)

    assert metadata["id"] == "kdu_student_handbook"
    assert "kdu_identity" in metadata["concerns"]
    assert "What is KDU" in body


def test_heading_chunks_respect_maximum_and_overlap() -> None:
    """Long sections are split under the limit with the configured overlap."""
    text = "# Planning\n" + " ".join(f"word{number}" for number in range(620))
    chunks = chunk_text(text)

    assert len(chunks) >= 3
    assert all(len(chunk["text"].split()) <= 300 for chunk in chunks)
    for previous, following in zip(chunks, chunks[1:]):
        assert previous["text"].split()[-40:] == following["text"].split()[:40]


def test_all_markdown_documents_produce_tagged_chunks() -> None:
    """Every current guide contributes chunks with its declared metadata."""
    chunks = build_chunks()
    document_ids = {chunk["id"] for chunk in chunks}

    assert len(document_ids) == 8
    assert all(chunk["text"] and chunk["concerns"] for chunk in chunks)
    assert all(chunk["chunk_id"].startswith(f"{chunk['id']}-") for chunk in chunks)


def test_reported_handbook_queries_use_the_expected_documents() -> None:
    """Each exact reported query routes to the document named in the request."""
    from src.ontology import load_ontology, map_concerns
    from src.retriever import embed_query, load_index, search
    from src.config import SIMILARITY_THRESHOLD

    cases = (
        ("if i am stress with the exam wht can i do", "exam_stress", "general_exam_stress"),
        ("What do I need to pass a course?", "exam", "exams_attendance"),
        ("Are there supplementary exams after semester 3?", "resit", "resits_supplementary"),
    )
    embeddings, chunks = load_index()
    for query, expected_concern, expected_document in cases:
        matches = map_concerns(load_ontology(), query)
        assert matches[0]["concern_id"] == expected_concern

        filtered = search(query, top_k=5, concern_id=expected_concern)
        assert filtered
        assert filtered[0]["id"] == expected_document
        assert filtered[0]["score"] >= SIMILARITY_THRESHOLD

        unfiltered = rank_chunks(embed_query(query), embeddings, chunks, top_k=5)
        assert any(result["id"] == expected_document for result in unfiltered)


def test_reported_document_queries_route_to_expected_source() -> None:
    """The shared ranker sends the six reported query types to their evidence files."""
    from src.ontology import load_ontology, map_concerns
    from src.retriever import search

    cases = (
        ("What grade is 78 marks?", "grading", "grading"),
        ("What happens if my SGPA is below 2.0?", "academic_performance", "discontinuation_performance"),
        ("What do I need to pass a course?", "exam", "exams_attendance"),
        ("Are there supplementary exams after semester 3?", "resit", "resits_supplementary"),
        ("This exam is killing me", "exam_stress", "general_exam_stress"),
    )
    graph = load_ontology()
    for query, expected_concern, expected_document in cases:
        matches = map_concerns(graph, query)
        assert matches[0]["concern_id"] == expected_concern
        results = search(query, top_k=5, concern_id=expected_concern)
        assert results
        assert results[0]["id"] == expected_document


def test_faq_front_matter_has_url_and_access_date() -> None:
    """The real FAQ source records its URL and local access date."""
    text = (DOCS_DIR / "student_handbook.md").read_text(encoding="utf-8")

    assert "url: https://kdu.ac.lk/" in text
    assert "accessed: 2026-12-29" in text


def test_reported_queries_final_prompts_include_filtered_source_chunks() -> None:
    """The final prompt contains the filtered evidence and exact user question."""
    from src.ontology import load_ontology, map_concerns
    from src.prompts import build_prompt
    from src.retriever import search

    cases = (
        ("if i am stress with the exam wht can i do", "exam_stress"),
        ("What do I need to pass a course?", "exam"),
        ("Are there supplementary exams after semester 3?", "resit"),
    )
    for query, concern_id in cases:
        matches = map_concerns(load_ontology(), query)
        assert matches[0]["concern_id"] == concern_id
        chunks = search(query, top_k=5, concern_id=concern_id)
        prompt = build_prompt(query, chunks, [], [])
        assert chunks
        assert "UNIVERSITY DOCUMENTS:" in prompt
        assert chunks[0]["chunk_id"] in prompt
        assert query in prompt


def test_document_boost_changes_ranking_without_excluding_chunks() -> None:
    """Ontology document boosts rank a linked document but keep all candidates."""
    embeddings = np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
    chunks = [
        {"id": "general_exam_stress", "concerns": ["exam_stress"]},
        {"id": "exams_attendance", "concerns": ["attendance"]},
        {"id": "other", "concerns": []},
    ]

    results = rank_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        embeddings,
        chunks,
        top_k=3,
        boost_document_ids={"exams_attendance"},
    )

    assert len(results) == 3
    assert results[0]["id"] == "exams_attendance"


def test_rank_chunks_sorts_by_cosine_and_filters_concern() -> None:
    """Ranking uses cosine similarity and respects the concern filter."""
    embeddings = np.array([[0.8, 0.6], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    chunks = [
        {"id": "first", "concerns": ["study_planning"]},
        {"id": "second", "concerns": ["exam_stress"]},
        {"id": "third", "concerns": ["study_planning"]},
    ]

    results = rank_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        embeddings,
        chunks,
        top_k=2,
        concern_id="study_planning",
    )

    assert [result["id"] for result in results] == ["third", "first"]
    assert np.isclose(results[0]["score"], 0.87)