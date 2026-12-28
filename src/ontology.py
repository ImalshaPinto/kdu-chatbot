"""Load the counselling ontology and query its document mappings."""

from pathlib import Path

import re

from rdflib import Graph, Literal, Namespace, RDF, RDFS
from rdflib.namespace import SKOS

from src.config import ONTOLOGY_DIR


EX = Namespace("https://kdu.ac.lk/ontology#")


def load_ontology(path: Path | None = None) -> Graph:
    """Load and return the Turtle ontology graph."""
    ontology_path = path or ONTOLOGY_DIR / "counselling.ttl"
    graph = Graph()
    graph.parse(ontology_path, format="turtle")
    return graph


def get_document_ids(graph: Graph) -> list[str]:
    """Return the IDs of all guidance documents in the graph."""
    query = """
        PREFIX ex: <https://kdu.ac.lk/ontology#>
        SELECT ?document_id
        WHERE {
            ?document a ex:GuidanceDocument ;
                      ex:documentId ?document_id .
        }
        ORDER BY ?document_id
    """
    return [str(row[0]) for row in graph.query(query)]


def get_document_concerns(graph: Graph, document_id: str) -> list[str]:
    """Return concern IDs linked to a document through the ontology."""
    query = """
        PREFIX ex: <https://kdu.ac.lk/ontology#>
        SELECT DISTINCT ?concern_id
        WHERE {
            ?document a ex:GuidanceDocument ;
                      ex:documentId ?stored_document_id .
            ?concern a ex:StudentConcern ;
                      ex:concernId ?concern_id ;
                      ex:describedIn ?document .
            FILTER (STR(?stored_document_id) = STR(?requested_document_id))
        }
        ORDER BY ?concern_id
    """
    rows = graph.query(
        query,
        initBindings={"requested_document_id": Literal(document_id)},
    )
    return [str(row[0]) for row in rows]


def map_concerns(graph: Graph, query: str) -> list[dict[str, str]]:
    """Match query words to concern labels and SKOS alternative labels."""
    normalized = re.sub(r"[^a-z0-9]+", " ", query.lower()).strip()
    words = set(normalized.split())
    matches: list[dict[str, str]] = []
    for concern in graph.subjects(RDF.type, EX.StudentConcern):
        concern_id = str(graph.value(concern, EX.concernId) or "")
        label_values = [str(graph.value(concern, RDFS.label) or "")]
        label_values.extend(str(value) for value in graph.objects(concern, SKOS.altLabel))
        labels = [re.sub(r"[^a-z0-9]+", " ", value.lower()).strip() for value in label_values]
        label_words = set(" ".join(labels).split())
        score = len(words & label_words) / max(len(words), 1)
        if normalized in labels:
            score = max(score, 1.0)
        if any(label in normalized and len(label) >= 4 for label in labels):
            score = max(score, 1.0)
        if any(normalized.startswith(label) or label.startswith(normalized) for label in labels if len(label) >= 8):
            score = max(score, 0.9)
        if score > 0:
            matches.append({"concern_id": concern_id, "label": label_values[0], "score": f"{score:.3f}"})
    matches.sort(key=lambda item: float(item["score"]), reverse=True)
    return matches[:3]


def get_ontology_facts(graph: Graph, concern_ids: list[str]) -> list[str]:
    """Return short facts for the matched concerns."""
    facts: list[str] = []
    for concern_id in concern_ids:
        concern_rows = graph.query(
            """
            PREFIX ex: <https://kdu.ac.lk/ontology#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?label ?document_id ?requires_referral
            WHERE {
                ?concern a ex:StudentConcern ; ex:concernId ?stored_concern_id .
                OPTIONAL { ?concern rdfs:label ?label }
                OPTIONAL {
                    ?concern ex:describedIn ?document .
                    ?document ex:documentId ?document_id
                }
                BIND(EXISTS { ?concern ex:requiresReferral ?service } AS ?requires_referral)
                FILTER (STR(?stored_concern_id) = STR(?requested_concern_id))
            }
            """,
            initBindings={"requested_concern_id": Literal(concern_id)},
        )
        for row in concern_rows:
            referral = "Yes" if bool(row[2]) else "No"
            facts.append(
                f"Concern: {row[0]}; document ID: {row[1] or 'none'}; referral required: {referral}"
            )
    return facts


def requires_referral(graph: Graph, concern_id: str) -> bool:
    """Return whether the concern requires a referral service."""
    query = """
        PREFIX ex: <https://kdu.ac.lk/ontology#>
        ASK {
            ?concern a ex:StudentConcern ;
                     ex:concernId ?stored_concern_id ;
                     ex:requiresReferral ?service .
            FILTER (STR(?stored_concern_id) = STR(?requested_concern_id))
        }
    """
    result = graph.query(
        query,
        initBindings={"requested_concern_id": Literal(concern_id)},
    )
    return bool(result)