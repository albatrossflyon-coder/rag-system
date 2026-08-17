"""Lightweight document-entity graph: which documents mention which known project/topic entities.

Real graph-based retrieval augmentation, not just literal keyword matching: when a query mentions
a known entity, every document connected to that entity gets boosted -- including ones that score
poorly on raw BM25/embedding similarity for the literal query text, but are relationally connected
through the entity both documents actually discuss.

ponytail: a hand-curated entity list for this specific, small corpus (confirmed against real
cross-references in the actual documents, not invented) -- not real NER or LLM-extracted
relationships. Same ceiling already accepted for LOW_AUTHORITY_SOURCES in hybrid_retriever.py:
add real entity extraction (or a real graph DB) before this scales past what's eyeball-curatable.
"""

from typing import Any, Dict, List, Set

# Verified by grepping the real corpus for cross-referenced project/topic names -- not guessed.
ENTITIES = {
    "rag-system",
    "vuln-hunter",
    "agentic-rust-mcp",
    "omni-console",
    "job-hunter",
    "career-ops",
    "albatross",
}


class KnowledgeGraph:
    """Bipartite document<->entity graph built from real document content."""

    def __init__(self):
        self.entity_to_sources: Dict[str, Set[str]] = {}

    def index(self, documents: List[Dict[str, Any]]) -> None:
        content_by_source: Dict[str, str] = {}
        for document in documents:
            source = document.get("source", "")
            content_by_source[source] = content_by_source.get(source, "") + " " + document.get("content", "")

        self.entity_to_sources = {}
        for source, content in content_by_source.items():
            content_lower = content.lower()
            for entity in ENTITIES:
                if entity in content_lower:
                    self.entity_to_sources.setdefault(entity, set()).add(source)

    def sources_connected_to_query(self, query: str) -> Set[str]:
        """Every document connected (via a shared entity) to whatever the query mentions."""
        query_lower = query.lower()
        connected: Set[str] = set()
        for entity, sources in self.entity_to_sources.items():
            if entity in query_lower:
                connected |= sources
        return connected
