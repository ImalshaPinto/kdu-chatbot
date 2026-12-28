"""Tests for the KDU student-handbook document ontology mappings."""

import re
from pathlib import Path

from rdflib import RDF
from rdflib.namespace import OWL

from src.ontology import (
    EX,
    get_document_concerns,
    get_document_ids,
    load_ontology,
    requires_referral,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
FRONT_MATTER_PATTERN = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)


def read_document_metadata(path: Path) -> tuple[str, set[str], str]:
    """Read the small, known front-matter format without extra packages."""
    text = path.read_text(encoding="utf-8")
    match = FRONT_MATTER_PATTERN.match(text)
    assert match is not None, f"Missing front matter in {path.name}"
    front_matter, body = match.groups()
    document_id = re.search(r"^id:\s*(\S+)\s*$", front_matter, re.MULTILINE)
    concern_block = re.search(
        r"^concerns:\s*\n((?:\s+-\s*\S+\s*\n?)+)",
        front_matter,
        re.MULTILINE,
    )
    inline_concerns = re.search(r"^concerns:\s*\[(.*?)\]\s*$", front_matter, re.MULTILINE)
    assert document_id is not None, f"Missing id in {path.name}"
    assert concern_block is not None or inline_concerns is not None, f"Missing concerns in {path.name}"
    if concern_block:
        concerns = set(re.findall(r"^\s+-\s*(\S+)\s*$", concern_block.group(1), re.MULTILINE))
    else:
        concerns = {item.strip() for item in inline_concerns.group(1).split(",") if item.strip()}
    return document_id.group(1), concerns, body


def test_each_document_maps_to_its_declared_concern() -> None:
    """Every guide's front-matter concern must exist in the Turtle mapping."""
    graph = load_ontology()
    documents = sorted(DOCS_DIR.glob("*.md"))
    document_ids = {read_document_metadata(path)[0] for path in documents}

    assert document_ids == set(get_document_ids(graph))
    for path in documents:
        document_id, declared_concerns, _ = read_document_metadata(path)
        assert declared_concerns
        assert declared_concerns <= set(get_document_concerns(graph, document_id))


def test_handbook_documents_are_all_mapped() -> None:
    """All supplied handbook documents are present and have ontology mappings."""
    documents = sorted(DOCS_DIR.glob("*.md"))
    assert len(documents) == 8

    graph = load_ontology()
    for path in documents:
        document_id, declared_concerns, _ = read_document_metadata(path)
        assert declared_concerns
        assert declared_concerns <= set(get_document_concerns(graph, document_id))


def test_ontology_has_required_concern_and_service_counts() -> None:
    """The ontology includes at least ten concerns and five services."""
    graph = load_ontology()
    concerns = set(graph.subjects(RDF.type, EX.StudentConcern))
    services = set(graph.subjects(RDF.type, EX.ReferralService))

    assert len(concerns) >= 10
    assert len(services) >= 5


def test_handbook_faq_topics_can_be_queried_for_pipeline_control() -> None:
    """The handbook maps all ten FAQ topics to the same student-handbook document."""
    graph = load_ontology()
    concerns = set(graph.subjects(RDF.type, EX.StudentConcern))
    assert len(concerns) >= 10
    assert "kdu_identity" in {str(graph.value(concern, EX.concernId) or "") for concern in concerns}
    assert get_document_concerns(graph, "kdu_student_handbook")
    assert get_document_concerns(graph, "general_exam_stress") == ["exam_stress"]
    for concern_id in ("exam", "attendance", "resit", "exam_stress"):
        assert any(str(graph.value(concern, EX.concernId) or "") == concern_id for concern in graph.subjects(RDF.type, EX.StudentConcern))
        assert EX.AcademicConcern in set(graph.objects(EX[concern_id], RDF.type))


def test_properties_have_object_or_datatype_types() -> None:
    """The requested ontology properties use their correct OWL categories."""
    graph = load_ontology()
    object_properties = (
        EX.hasConcern,
        EX.supportedBy,
        EX.recommendsResource,
        EX.requiresReferral,
        EX.relatedTo,
        EX.describedIn,
    )
    data_properties = (
        EX.title,
        EX.description,
        EX.source,
        EX.applicableConcern,
        EX.eligibility,
        EX.contact,
        EX.availability,
        EX.urgencyLevel,
    )

    assert all((property_iri, RDF.type, OWL.ObjectProperty) in graph for property_iri in object_properties)
    assert all((property_iri, RDF.type, OWL.DatatypeProperty) in graph for property_iri in data_properties)