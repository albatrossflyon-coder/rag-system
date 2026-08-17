"""Derive a retrieval-confidence state from real, already-computed signals -- not another LLM call."""

from typing import Any, Dict, List, Optional

INSUFFICIENT_PHRASE = "I don't have information on this in the provided context."
MIN_HIGH_CONFIDENCE_RERANK_SCORE = 0.3
MIN_HIGH_CONFIDENCE_SOURCES = 2


def assess_confidence(
    answer: str,
    reranked_context: List[Dict[str, Any]],
    citation_check: Dict[str, Any],
    conflicts: Optional[List[str]] = None,
) -> str:
    """Return one of: insufficient_evidence, conflicting_evidence, stale_evidence, medium_confidence, high_confidence."""
    if not reranked_context or INSUFFICIENT_PHRASE in answer:
        return "insufficient_evidence"

    if conflicts:
        return "conflicting_evidence"

    citations = citation_check.get("citations", [])
    if citations and all(citation.get("stale") for citation in citations):
        return "stale_evidence"

    if citation_check["flagged"]:
        return "medium_confidence"

    top_score = max((doc.get("rerank_score", 0.0) for doc in reranked_context), default=0.0)
    distinct_sources = len({doc.get("source") for doc in reranked_context})

    if top_score >= MIN_HIGH_CONFIDENCE_RERANK_SCORE and distinct_sources >= MIN_HIGH_CONFIDENCE_SOURCES:
        return "high_confidence"

    return "medium_confidence"
