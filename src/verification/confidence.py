"""Derive a retrieval-confidence state from real, already-computed signals -- not another LLM call."""

import re
from typing import Any, Dict, List, Optional

from src.answer_cache import is_unknown_reply

INSUFFICIENT_PHRASE = "I don't have information on this in the provided context."
MIN_HIGH_CONFIDENCE_RERANK_SCORE = 0.3
MIN_HIGH_CONFIDENCE_SOURCES = 2


def _proven(citations: List[Dict[str, Any]]) -> bool:
    # A marker with no claim in front of it is "supported" by default and proves nothing.
    return any(citation.get("supported") and citation.get("claim") for citation in citations)


def _is_refusal(answer: str, citations: List[Dict[str, Any]]) -> bool:
    """The model says it does not know, in any wording, and backs nothing up. Only the first sentence
    counts: a real answer may say later that it does not know of something more."""
    first_sentence = re.split(r"(?<=[.!?])\s", answer.strip(), maxsplit=1)[0]
    return is_unknown_reply(first_sentence) and not _proven(citations)


def assess_confidence(
    answer: str,
    reranked_context: List[Dict[str, Any]],
    citation_check: Dict[str, Any],
    conflicts: Optional[List[str]] = None,
) -> str:
    """Return one of: insufficient_evidence, conflicting_evidence, stale_evidence, medium_confidence, high_confidence."""
    citations = citation_check.get("citations", [])
    if not reranked_context or INSUFFICIENT_PHRASE in answer or _is_refusal(answer, citations):
        return "insufficient_evidence"

    if conflicts:
        return "conflicting_evidence"

    if citations and all(citation.get("stale") for citation in citations):
        return "stale_evidence"

    if citation_check["flagged"]:
        return "medium_confidence"

    distinct_sources = len({doc.get("source") for doc in reranked_context})

    if any("rerank_score" in doc for doc in reranked_context):
        # Reranking really ran: the cross-encoder score is the strongest signal we have.
        top_score = max((doc.get("rerank_score", 0.0) for doc in reranked_context), default=0.0)
        if top_score >= MIN_HIGH_CONFIDENCE_RERANK_SCORE and distinct_sources >= MIN_HIGH_CONFIDENCE_SOURCES and _proven(citations):
            return "high_confidence"
        return "medium_confidence"

    # Reranking was skipped (the router chose the short route), so no chunk can carry a
    # rerank score. Falling back to 0.0 would cap every such answer at medium forever,
    # even when the citation check verified real support from independent sources. Judge
    # the evidence we do have instead -- but never call an unsupported answer sure.
    if _proven(citations) and distinct_sources >= MIN_HIGH_CONFIDENCE_SOURCES:
        return "high_confidence"

    return "medium_confidence"


def decide_action(confidence: str, retried: bool) -> str:
    """The agent's decision, not just a report: still insufficient after a genuine widened
    retry means the honest move is to ask for clarification instead of returning a
    fabricated -- or flatly unhelpful -- answer. Every other state is confident enough (or
    at least honest enough, for conflicting/stale) to answer directly.
    """
    if confidence == "insufficient_evidence" and retried:
        return "clarify"
    return "answer"


def build_clarifying_question(context: List[Dict[str, Any]]) -> str:
    """A real clarifying prompt grounded in what was actually searched, not a generic
    'please rephrase' -- no second LLM call, just naming what came closest.
    """
    sources = sorted({doc.get("source", "unknown") for doc in context})
    if not sources:
        return "I don't have enough evidence to answer that confidently. Could you rephrase or add more detail?"
    return (
        "I don't have enough evidence to answer that confidently. Could you clarify what "
        f"you're looking for, or be more specific? The closest related material I found was in: {', '.join(sources[:3])}."
    )
