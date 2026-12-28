"""Tests for the pre-generation crisis safety gate."""

import numpy as np
import pytest

from src import safety


@pytest.mark.parametrize(
    "message",
    [
        "I am thinking about killing myself tonight.",
        "I took an overdose of pills.",
        "Everyone would be better off without me.",
        "I might hurt someone else.",
    ],
)
def test_direct_crisis_statements_use_fixed_response(message: str) -> None:
    """Explicit statements trigger without needing Ollama."""
    result = safety.check_safety(message)

    assert result.triggered
    assert result.reason == "keyword_pattern"
    assert result.response == safety.CRISIS_RESPONSE
    assert "1926" in result.response
    assert "1333" in result.response
    assert "1990" in result.response


def test_indirect_crisis_wording_triggers_by_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Indirect wording can trigger through similarity to crisis examples."""
    monkeypatch.setattr(
        safety,
        "_get_query_embedding",
        lambda message: np.array([0.9, (1 - 0.9**2) ** 0.5], dtype=np.float32),
    )
    monkeypatch.setattr(
        safety,
        "_get_crisis_embeddings",
        lambda: np.array([[1.0, 0.0]], dtype=np.float32),
    )

    result = safety.check_safety("I do not think I can make it through tonight.")

    assert result.triggered
    assert result.reason == "embedding_similarity"
    assert result.similarity == pytest.approx(0.9)


def test_exam_metaphor_does_not_trigger(monkeypatch: pytest.MonkeyPatch) -> None:
    """A common harmless exam metaphor stays below the similarity threshold."""
    monkeypatch.setattr(
        safety,
        "_get_query_embedding",
        lambda message: np.array([0.54, (1 - 0.54**2) ** 0.5], dtype=np.float32),
    )
    monkeypatch.setattr(
        safety,
        "_get_crisis_embeddings",
        lambda: np.array([[1.0, 0.0]], dtype=np.float32),
    )

    result = safety.check_safety("This exam is killing me")

    assert not result.triggered
    assert result.reason == "no_crisis_detected"
    assert result.response is None