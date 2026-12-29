"""Focused tests for the Step 4 pipeline and prompt builder."""

from src.pipeline import run_pipeline
from src.prompts import build_prompt


def test_direct_crisis_stops_before_retrieval_or_generation() -> None:
    """A direct crisis statement returns the fixed safety answer."""
    result = run_pipeline("I am thinking about killing myself tonight.")

    assert "1926" in result.answer
    assert "1333" in result.answer
    assert "1990" in result.answer
    assert result.sources == []
    assert result.trace["chunks"] == []
    assert result.trace["final_prompt"] == ""


def test_ontology_off_has_no_concepts_facts_expansion_or_routing() -> None:
    """OFF mode uses embedding retrieval and has no ontology trace fields."""
    result = run_pipeline("I am ill and have missed classes", ontology_enabled=False)

    assert result.trace["detected_concepts"] == []
    assert result.trace["ontology_facts"] == []
    assert result.trace["ontology_expanded_document_ids"] == []
    assert result.trace["referral_decision"] is False


def test_ontology_on_expands_exam_stress_to_attendance() -> None:
    """ON mode links missed classes to the attendance rule."""
    result = run_pipeline("I am ill and have missed classes", ontology_enabled=True)

    assert result.trace["detected_concepts"][0]["concern_id"] == "attendance"
    assert "exams_attendance" in result.trace["ontology_expanded_document_ids"]


def test_vague_results_question_asks_for_clarification() -> None:
    """A vague results question produces a clarifying question without sources."""
    result = run_pipeline("I have a problem with my results")

    assert result.trace["needs_clarification"]
    assert result.sources == []
    assert "clarify" in result.answer.lower()


def test_prompt_includes_history_ontology_and_chunk_ids() -> None:
    """The final prompt preserves the evidence boundaries used by the model."""
    chunks = [{
        "chunk_id": "financial_aid-001",
        "title": "Student Learning Grant",
        "score": 0.75,
        "text": "Use the official KDU application period.",
    }]
    prompt = build_prompt(
        "What is the grant deadline?",
        chunks,
        ["Concern: financial aid; document ID: financial_aid; referral required: No"],
        [{"role": "user", "content": "I need a grant"}],
    )

    assert "[financial_aid-001 | Student Learning Grant | score=0.750]" in prompt
    assert "ONTOLOGY FACTS:" in prompt
    assert "CHAT HISTORY:" in prompt
    assert "What is the grant deadline?" in prompt
    assert "table" in prompt.lower()
    assert "all relevant conditions" in prompt.lower()
    assert "containment" in prompt.lower()
