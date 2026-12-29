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


STOP_WORDS = {
    "a", "about", "am", "an", "and", "are", "at", "be", "can", "do", "does", "for",
    "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "the", "this",
    "to", "up", "what", "when", "where", "who", "with", "you",
}


def _terms(text: str) -> list[str]:
    """Lower-case, split into words, drop filler words and simple plurals."""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 3:
            word = word[:-1]
        words.append(word)
    return words


def map_concerns(graph: Graph, query: str) -> list[dict[str, str]]:
    """Match a concern only when ALL words of one of its labels are in the query."""
    words = set(_terms(query))
    matches: list[dict[str, str]] = []
    for concern in graph.subjects(RDF.type, EX.StudentConcern):
        concern_id = str(graph.value(concern, EX.concernId) or "")
        label = str(graph.value(concern, RDFS.label) or "")
        phrases = [label] + [str(value) for value in graph.objects(concern, SKOS.altLabel)]
        hits = [phrase for phrase in phrases if _terms(phrase) and set(_terms(phrase)) <= words]
        if hits:
            # A longer matching phrase is more specific, so it ranks higher.
            best = max(hits, key=lambda phrase: len(set(_terms(phrase))))
            score = len(set(_terms(best))) / max(len(words), 1)
            matches.append({
                "concern_id": concern_id,
                "label": label,
                "matched_phrase": best,
                "score": f"{score:.3f}",
            })
    matches.sort(key=lambda item: (-float(item["score"]), item["concern_id"]))
    return matches[:3]


def get_recommended_helplines(graph: Graph, concern_ids: list[str]) -> list[str]:
    """Return national helplines linked to the concerns by recommendsResource."""
    lines: set[str] = set()
    for concern_id in concern_ids:
        for service in graph.objects(EX[concern_id], EX.recommendsResource):
            contact = graph.value(service, EX.contact)
            title = graph.value(service, EX.title)
            if contact and title:
                lines.add(f"{contact} ({title})")
    return sorted(lines)


def get_related_document_ids(graph: Graph, concern_ids: list[str]) -> list[str]:
    """Follow describedIn and relatedTo to collect linked handbook document IDs."""
    document_ids: set[str] = set()
    visited_concerns: set[str] = set()
    pending = list(concern_ids)

    while pending:
        concern_id = pending.pop()
        if concern_id in visited_concerns:
            continue
        visited_concerns.add(concern_id)

        concern_rows = graph.query(
            """
            PREFIX ex: <https://kdu.ac.lk/ontology#>
            SELECT ?concern
            WHERE {
                ?concern ex:concernId ?stored_concern_id .
                FILTER (STR(?stored_concern_id) = STR(?requested_concern_id))
            }
            """,
            initBindings={"requested_concern_id": Literal(concern_id)},
        )
        for row in concern_rows:
            concern = row[0]
            for document in graph.objects(concern, EX.describedIn):
                document_id = graph.value(document, EX.documentId)
                if document_id:
                    document_ids.add(str(document_id))
            for related in graph.objects(concern, EX.relatedTo):
                related_id = graph.value(related, EX.concernId)
                if related_id:
                    pending.append(str(related_id))

    return sorted(document_ids)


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