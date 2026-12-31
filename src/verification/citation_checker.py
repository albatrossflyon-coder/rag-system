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
from typing import Any, Dict, Iterable, List, Optional

from src.retrieval.vector_store import cosine_similarity, embed_texts, get_shared_embedding_model

CITATION_RE = re.compile(r"\[Source:\s*([^\]]+)\]", re.IGNORECASE)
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


def _split_claims(
    answer: str, known_sources: Optional[Iterable[str]] = None
) -> List[tuple]:
    """Split the answer into (claim_text, cited_source) pairs, one per cited file.

    A single [Source: ...] marker may name several files separated by a comma or
    semicolon, optionally repeating the word Source:. A known source name that
    itself contains a comma is kept whole when it is the marker's entire text.
    """
    known = set(known_sources or ())
    trim_chars = " \t\r\n`'\""
    separator = re.compile(r"\s*[,;]\s*(?:source\s*:\s*)?", re.IGNORECASE)
    claims = []
    last_end = 0
    for match in CITATION_RE.finditer(answer):
        claim_text = answer[last_end:match.start()].strip()
        raw = match.group(1)
        whole = raw.strip(trim_chars)
        if whole and whole in known:
            sources = [whole]
        else:
            sources = [part.strip(trim_chars) for part in separator.split(raw)]
            sources = [source for source in sources if source]
            if not sources:
                sources = [whole]
        for source in sources:
            claims.append((claim_text, source))
        last_end = match.end()
    # Capture remaining text after the last [Source: ...] marker
    if last_end < len(answer) and claims:
        claims[-1] = (claims[-1][0] + " " + answer[last_end:].strip(), claims[-1][1])
    return claims


def _provenance(document: Optional[Dict[str, Any]], key: str) -> Any:
    """Read optional provenance from a chunk, supporting old nested metadata."""
    if not isinstance(document, dict):
        return None
    value = document.get(key)
    if value is not None:
        return value
    metadata = document.get("metadata")
    if isinstance(metadata, dict):
        return metadata.get(key)
    return None


def verify_citations(answer: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check every citation in `answer` against the actual retrieved `context`.

    Returns {checked, supported, flagged, citations} -- citations is the full
    per-claim breakdown, flagged is just the ones that failed either check.
    Each citation also carries optional heading and page_number provenance from
    the chunk that best supports its claim; legacy chunks without those fields
    load with None values.
    """
    known_sources = {document.get("source", "unknown") for document in context}
    claims = _split_claims(answer, known_sources)
    if not claims:
        return {"checked": 0, "supported": 0, "flagged": [], "citations": []}

    chunks_by_source: Dict[str, List[Dict[str, Any]]] = {}
    embeddings_by_source: Dict[str, List[List[float]]] = {}
    modified_at_by_source: Dict[str, Optional[float]] = {}
    for document in context:
        source = document.get("source", "unknown")
        chunks_by_source.setdefault(source, []).append(document)
        modified_at = (document.get("metadata") or {}).get("modified_at")
        if modified_at:
            modified_at_by_source[source] = max(modified_at, modified_at_by_source.get(source, 0.0))

    model = get_shared_embedding_model()
    claim_texts = [claim for claim, source in claims if claim and source in chunks_by_source]
    claim_embeddings = iter(embed_texts(model, claim_texts)) if claim_texts else iter([])

    # Retrieval/reranking already embedded these chunks. Embed a source's chunks
    # only when at least one arrived without a vector (e.g. hand-built context in
    # tests), and do it once per source, keeping chunk and vector order aligned.
    for source, documents in chunks_by_source.items():
        if all("embedding" in document for document in documents):
            embeddings_by_source[source] = [document["embedding"] for document in documents]
        else:
            embeddings_by_source[source] = embed_texts(model, [document["content"] for document in documents])

    citations: List[Dict[str, Any]] = []
    flagged: List[Dict[str, Any]] = []

    for claim, source in claims:
        exists = source in chunks_by_source
        source_chunks = chunks_by_source.get(source, [])
        matching_chunk = source_chunks[0] if source_chunks else None
        result: Dict[str, Any] = {
            "claim": claim,
            "source": source,
            "exists": exists,
            "stale": _is_stale(modified_at_by_source.get(source)) if exists else False,
            "heading": _provenance(matching_chunk, "heading"),
            "page_number": _provenance(matching_chunk, "page_number"),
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
            scored_chunks = [
                (cosine_similarity(claim_embedding, chunk_embedding), document)
                for document, chunk_embedding in zip(source_chunks, chunk_embeddings)
            ]
            similarity, matching_chunk = max(scored_chunks, key=lambda item: item[0])
            result["similarity"] = round(similarity, 3)
            result["supported"] = similarity >= SUPPORT_THRESHOLD
            result["heading"] = _provenance(matching_chunk, "heading")
            result["page_number"] = _provenance(matching_chunk, "page_number")

        citations.append(result)
        if not result["supported"]:
            flagged.append(result)

    return {
        "checked": len(citations),
        "supported": sum(1 for c in citations if c["supported"]),
        "flagged": flagged,
        "citations": citations,
    }
