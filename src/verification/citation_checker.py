"""Post-generation citation verification: does every [Source: X] citation actually check out?

Two checks per citation, both real and cheap (no second LLM call):
1. Existence -- was X actually one of the retrieved sources, or did the model invent a filename?
2. Support  -- does the cited chunk's content actually semantically back the claim text that
   precedes the citation? (embedding cosine similarity)

ponytail: similarity-based support is a proxy for entailment, not a real NLI model -- it flags
likely-unsupported claims for review, it doesn't formally prove support. Upgrade path if this
ever needs to be airtight: a real cross-encoder entailment model instead of cosine similarity.
"""

import re
import time
from typing import Any, Dict, List, Optional

from src.retrieval.vector_store import cosine_similarity, embed_texts, get_shared_embedding_model

CITATION_RE = re.compile(r"\[Source:\s*([^\]]+)\]")
CONFLICT_RE = re.compile(r"\[Conflict:\s*([^\]]+)\]")
SUPPORT_THRESHOLD = 0.55

# Matches HybridRetriever's RECENCY_HALF_LIFE_DAYS -- same "old" cutoff for the ranking
# boost and this flag, so a source that stops getting a recency boost also reads as stale.
STALE_THRESHOLD_DAYS = 90


def _is_stale(modified_at: Optional[float]) -> bool:
    if not modified_at:
        return False
    age_days = (time.time() - modified_at) / 86400.0
    return age_days > STALE_THRESHOLD_DAYS


def parse_conflicts(answer: str) -> List[str]:
    """Pull out every [Conflict: ...] marker the generator flagged while writing the answer.

    ponytail: this is self-reported by the LLM during generation, not independently verified
    the way citations are -- there's no ground truth to check a claimed conflict against.
    Embeddings can't do this instead: two contradicting sentences ("OAuth is supported" /
    "OAuth was removed") sit close together in vector space because they're topically the
    same, so cosine similarity can't tell agreement from disagreement.
    """
    return [match.group(1).strip() for match in CONFLICT_RE.finditer(answer)]


def _split_claims(answer: str) -> List[tuple]:
    """Split the answer into (claim_text, cited_source) pairs, one per [Source: ...] marker."""
    claims = []
    last_end = 0
    for match in CITATION_RE.finditer(answer):
        claim_text = answer[last_end:match.start()].strip()
        claims.append((claim_text, match.group(1).strip()))
        last_end = match.end()
    return claims


def verify_citations(answer: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check every citation in `answer` against the actual retrieved `context`.

    Returns {checked, supported, flagged, citations} -- citations is the full
    per-claim breakdown, flagged is just the ones that failed either check.
    """
    claims = _split_claims(answer)
    if not claims:
        return {"checked": 0, "supported": 0, "flagged": [], "citations": []}

    chunks_by_source: Dict[str, List[str]] = {}
    embeddings_by_source: Dict[str, List[List[float]]] = {}
    modified_at_by_source: Dict[str, Optional[float]] = {}
    for document in context:
        source = document.get("source", "unknown")
        chunks_by_source.setdefault(source, []).append(document["content"])
        if "embedding" in document:
            embeddings_by_source.setdefault(source, []).append(document["embedding"])
        modified_at = document.get("metadata", {}).get("modified_at")
        if modified_at:
            modified_at_by_source[source] = max(modified_at, modified_at_by_source.get(source, 0.0))

    model = get_shared_embedding_model()
    claim_texts = [claim for claim, _ in claims if claim]
    claim_embeddings = iter(embed_texts(model, claim_texts)) if claim_texts else iter([])

    # Retrieval/reranking already embedded these chunks -- only embed a source's chunks here
    # if they arrived without vectors (e.g. hand-built context in tests), and only once per
    # source total, not once per claim that cites it.
    for source, chunks in chunks_by_source.items():
        if source not in embeddings_by_source:
            embeddings_by_source[source] = embed_texts(model, chunks)

    citations: List[Dict[str, Any]] = []
    flagged: List[Dict[str, Any]] = []

    for claim, source in claims:
        exists = source in chunks_by_source
        result: Dict[str, Any] = {
            "claim": claim,
            "source": source,
            "exists": exists,
            "stale": _is_stale(modified_at_by_source.get(source)) if exists else False,
        }

        if not exists:
            result["supported"] = False
            result["similarity"] = 0.0
        elif not claim:
            # A citation with no preceding claim text (e.g. a trailing marker) has nothing to verify.
            result["supported"] = True
            result["similarity"] = None
        else:
            claim_embedding = next(claim_embeddings)
            chunk_embeddings = embeddings_by_source[source]
            similarity = max(cosine_similarity(claim_embedding, chunk) for chunk in chunk_embeddings)
            result["similarity"] = round(similarity, 3)
            result["supported"] = similarity >= SUPPORT_THRESHOLD

        citations.append(result)
        if not result["supported"]:
            flagged.append(result)

    return {
        "checked": len(citations),
        "supported": sum(1 for c in citations if c["supported"]),
        "flagged": flagged,
        "citations": citations,
    }
