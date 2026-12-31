"""Hybrid retrieval: BM25 lexical scoring + real local semantic vector search, fused with RRF.

Also applies a recency boost (fresher documents rank slightly higher), a
source-authority weight (a self-documented "wishlist, not real data" file
ranks below primary sources), and collapses near-duplicate chunks (same
fact appearing in two source docs) before the final top_k cut.
"""

import math
import re
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional

from .feedback_store import FeedbackStore
from .knowledge_graph import KnowledgeGraph
from .vector_store import VectorStore, cosine_similarity

TOKEN_RE = re.compile(r"\w+(?:\+\+|#)?")

RECENCY_HALF_LIFE_DAYS = 90.0
RECENCY_MAX_BOOST = 0.2  # newest docs get up to +20% score; old docs get no penalty, just no boost
DEDUP_SIMILARITY_THRESHOLD = 0.95

# ponytail: a hand-curated authority list for this specific, small corpus --
# not a general per-document authority field (frontmatter, ingestion-time
# tag). Add real per-document tagging before this scales past a corpus small
# enough to eyeball by hand. Each entry is self-documented in its own content
# as lower-trust: job-listings-index.md's own text says "strategy reference
# only... not real postings."
LOW_AUTHORITY_SOURCES = {"job-listings-index.md"}
AUTHORITY_DISCOUNT = 0.85

# Hierarchical retrieval: rank at the document level first (best chunk per source), then only let
# chunks from the top-ranked documents compete for the final chunk-level cut -- instead of ranking
# every chunk flat across the whole corpus regardless of which document it came from. A document
# with several genuinely relevant chunks should win over an isolated one-off match in an otherwise
# unrelated document, even if that one chunk individually scores well.
TOP_N_DOCUMENTS = 3

# Personalized retrieval: boost chunks whose source or content mentions one of the caller's
# current-focus topics. Deliberately a keyword match against real text, not a topic-classifier
# model -- same "boring over clever" choice as the rest of this file's scoring multipliers.
PERSONALIZATION_BOOST = 1.15

# Learning from failed searches: a source that previously resolved a similar query only after a
# widened retry gets a smaller head start next time, so the same miss is less likely to repeat.
FEEDBACK_BOOST = 1.1

# GraphRAG: a document connected (via a shared entity) to whatever the query mentions gets a
# boost, even if it scores poorly on raw text similarity for the literal query.
GRAPH_BOOST = 1.1


class HybridRetriever:
    """Combine BM25 lexical retrieval with real semantic (embedding) search."""

    def __init__(
        self,
        top_k: int = 5,
        use_pinecone: bool = False,
        collection_name: str = "rag_corpus",
        active_focus_topics: Optional[List[str]] = None,
        feedback_store: Optional[FeedbackStore] = None,
    ):
        self.top_k = top_k
        self.use_pinecone = use_pinecone
        self.active_focus_topics = [topic.lower() for topic in (active_focus_topics or [])]
        self.feedback_store = feedback_store
        self.knowledge_graph = KnowledgeGraph()
        self.documents: List[Dict[str, Any]] = []
        self.doc_term_counts: List[Counter[str]] = []
        self.doc_lengths: List[int] = []
        self.term_idf: Dict[str, float] = {}
        self.avg_doc_length = 0.0
        self.k1 = 1.5
        self.b = 0.75
        self.vector_store = VectorStore(collection_name=collection_name)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        # Lowercase first, then fold accents: NFKD decomposes them, the
        # combining marks U+0300-U+036F are dropped, and NFC recomposes the
        # rest so "Zürich" and "Zurich" produce the same token.
        folded = unicodedata.normalize("NFKD", text.lower())
        folded = "".join(char for char in folded if not 0x0300 <= ord(char) <= 0x036F)
        folded = unicodedata.normalize("NFC", folded)

        cjk_ranges = (
            (0x3005, 0x3006),    # iteration and closing marks
            (0x3040, 0x30FF),    # Hiragana and Katakana
            (0x31F0, 0x31FF),    # Katakana phonetic extensions
            (0x3400, 0x4DBF),    # CJK unified ideographs extension A
            (0x4E00, 0x9FFF),    # CJK unified ideographs
            (0xF900, 0xFAFF),    # CJK compatibility ideographs
            (0xFF66, 0xFF9F),    # Halfwidth Katakana
            (0x20000, 0x2EBEF),  # CJK unified ideographs extensions B-F
        )

        def is_cjk(char: str) -> bool:
            code = ord(char)
            return any(start <= code <= end for start, end in cjk_ranges)

        tokens: List[str] = []
        for raw in TOKEN_RE.findall(folded):
            suffix = ""
            if raw.endswith("++"):
                raw, suffix = raw[:-2], "++"
            elif raw.endswith("#"):
                raw, suffix = raw[:-1], "#"

            # Split a matched run into CJK and non-CJK pieces. Without this,
            # \w+ would merge adjacent scripts such as "abc東京" into one token.
            runs: List[tuple] = []
            for char in raw:
                char_is_cjk = is_cjk(char)
                if runs and runs[-1][1] == char_is_cjk:
                    runs[-1] = (runs[-1][0] + char, char_is_cjk)
                else:
                    runs.append((char, char_is_cjk))

            for position, (run, run_is_cjk) in enumerate(runs):
                if run_is_cjk:
                    if len(run) == 1:
                        tokens.append(run)
                    else:
                        tokens.extend(run[index:index + 2] for index in range(len(run) - 1))
                    continue
                token = run
                if position == len(runs) - 1 and suffix and run[0].isalpha():
                    token += suffix
                tokens.append(token)

        return tokens

    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index chunked documents for hybrid retrieval."""
        if self.use_pinecone:
            raise NotImplementedError("Pinecone indexing is not wired for the local Phase 1b corpus run.")
        if not documents:
            raise ValueError("No documents were provided for indexing.")

        self.documents = [dict(doc) for doc in documents]
        self.doc_term_counts = [Counter(self._tokenize(doc["content"])) for doc in self.documents]
        self.doc_lengths = [sum(term_counts.values()) or 1 for term_counts in self.doc_term_counts]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)

        doc_freqs: Counter[str] = Counter()
        for term_counts in self.doc_term_counts:
            doc_freqs.update(term_counts.keys())

        doc_count = len(self.documents)
        self.term_idf = {
            term: math.log(((doc_count - freq + 0.5) / (freq + 0.5)) + 1.0)
            for term, freq in doc_freqs.items()
        }

        # The keyword index is self.documents itself; the vector index gets the
        # same per-chunk provenance as metadata so both retrieval paths retain it.
        vector_metadatas = []
        for document in self.documents:
            metadata = dict(document.get("metadata") or {})
            metadata["heading"] = document.get("heading")
            metadata["page_number"] = document.get("page_number")
            vector_metadatas.append(metadata)
        self.vector_store.index([doc["content"] for doc in self.documents], metadatas=vector_metadatas)
        self.knowledge_graph.index(self.documents)

    def _bm25_score(self, query_terms: List[str], doc_index: int) -> float:
        term_counts = self.doc_term_counts[doc_index]
        doc_length = self.doc_lengths[doc_index]
        score = 0.0

        for term in query_terms:
            tf = term_counts.get(term, 0)
            if tf == 0:
                continue
            idf = self.term_idf.get(term, 0.0)
            norm = 1 - self.b + self.b * (doc_length / max(self.avg_doc_length, 1.0))
            score += idf * ((tf * (self.k1 + 1)) / (tf + self.k1 * norm))

        return score

    def _recency_multiplier(self, modified_at: Optional[float]) -> float:
        if modified_at is None:
            return 1.0
        age_days = max((time.time() - modified_at) / 86400.0, 0.0)
        return 1.0 + RECENCY_MAX_BOOST * math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)

    @staticmethod
    def _authority_multiplier(source: str) -> float:
        return AUTHORITY_DISCOUNT if source in LOW_AUTHORITY_SOURCES else 1.0

    def _personalization_multiplier(self, source: str, content: str) -> float:
        if not self.active_focus_topics:
            return 1.0
        haystack = f"{source} {content}".lower()
        return PERSONALIZATION_BOOST if any(topic in haystack for topic in self.active_focus_topics) else 1.0

    def _restrict_to_top_documents(self, ranked_indices: List[int], scores: Dict[int, float], effective_top_k: int) -> List[int]:
        """Keep only chunks whose source is among the top-ranked documents (by that document's
        best-scoring chunk). Widens past TOP_N_DOCUMENTS if needed so there are still enough
        candidate chunks left to fill effective_top_k -- the hierarchy narrows the field, it
        doesn't starve it.
        """
        doc_best_score: Dict[str, float] = {}
        for index in ranked_indices:
            source = self.documents[index].get("source", "")
            doc_best_score[source] = max(doc_best_score.get(source, 0.0), scores[index])

        ranked_sources = sorted(doc_best_score, key=lambda source: doc_best_score[source], reverse=True)

        eligible_sources: set = set()
        eligible_chunk_count = 0
        for source in ranked_sources:
            eligible_sources.add(source)
            eligible_chunk_count += sum(1 for index in ranked_indices if self.documents[index].get("source", "") == source)
            if len(eligible_sources) >= TOP_N_DOCUMENTS and eligible_chunk_count >= effective_top_k:
                break

        return [index for index in ranked_indices if self.documents[index].get("source", "") in eligible_sources]

    def _dedup(self, ranked_indices: List[int]) -> List[int]:
        """Drop near-duplicate chunks (kept in descending score order), keeping the first (highest-scored) copy."""
        if not ranked_indices:
            return []
        kept: List[int] = []
        kept_embeddings: List[List[float]] = []
        for index in ranked_indices:
            try:
                embedding = self.vector_store.get_embedding(index)
            except IndexError:
                continue
            if any(cosine_similarity(embedding, other) >= DEDUP_SIMILARITY_THRESHOLD for other in kept_embeddings):
                continue
            kept.append(index)
            kept_embeddings.append(embedding)
        return kept

    def retrieve_hybrid(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve with BM25 sparse scoring + real semantic vector search + RRF, weighted and deduped.

        `top_k` overrides the instance default for this call only -- used by
        the sufficiency-retry path to widen the window on a single retry
        without mutating retriever state other callers share.
        """
        if not self.documents:
            raise RuntimeError("Retriever has not been indexed yet. Load and index the corpus first.")
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        effective_top_k = top_k or self.top_k
        query_terms = self._tokenize(query)
        sparse_scores = [self._bm25_score(query_terms, index) for index in range(len(self.documents))]
        sparse_ranking = sorted(range(len(self.documents)), key=lambda index: sparse_scores[index], reverse=True)
        dense_ranking = self.vector_store.rank_all(query)

        rrf_scores: Dict[int, float] = {}
        window = max(effective_top_k * 3, len(self.documents))
        for rank, index in enumerate(sparse_ranking[:window]):
            rrf_scores[index] = rrf_scores.get(index, 0.0) + 1 / (rank + 60)
        for rank, index in enumerate(dense_ranking[:window]):
            rrf_scores[index] = rrf_scores.get(index, 0.0) + 1 / (rank + 60)

        feedback_boost_sources = self.feedback_store.find_boost_sources(query) if self.feedback_store else set()
        graph_boost_sources = self.knowledge_graph.sources_connected_to_query(query)

        for index in rrf_scores:
            document = self.documents[index]
            modified_at = document.get("metadata", {}).get("modified_at")
            source = document.get("source", "")
            rrf_scores[index] *= self._recency_multiplier(modified_at)
            rrf_scores[index] *= self._authority_multiplier(source)
            rrf_scores[index] *= self._personalization_multiplier(source, document.get("content", ""))
            if source in feedback_boost_sources:
                rrf_scores[index] *= FEEDBACK_BOOST
            if source in graph_boost_sources:
                rrf_scores[index] *= GRAPH_BOOST

        fused_ranking = sorted(rrf_scores, key=lambda index: rrf_scores[index], reverse=True)
        fused_ranking = self._restrict_to_top_documents(fused_ranking, rrf_scores, effective_top_k)
        deduped_ranking = self._dedup(fused_ranking)
        final_indices = deduped_ranking[:effective_top_k]

        results: List[Dict[str, Any]] = []
        for index in final_indices:
            result = dict(self.documents[index])
            result["sparse_score"] = sparse_scores[index]
            result["fusion_score"] = rrf_scores[index]
            result["embedding"] = self.vector_store.get_embedding(index)
            results.append(result)

        return results
