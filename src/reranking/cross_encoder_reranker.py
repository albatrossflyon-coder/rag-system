"""Rerank retrieved documents using Cohere when available, else local semantic embedding similarity."""

import os
from typing import Any, Dict, List

try:
    import cohere
except ImportError:  # pragma: no cover - depends on optional package
    cohere = None

from src.retrieval.vector_store import cosine_similarity, embed_texts, get_shared_embedding_model


class CrossEncoderReranker:
    """Rerank retrieved documents while preserving source metadata."""

    def __init__(self, use_cohere: bool = True):
        self.use_cohere = use_cohere and cohere is not None
        self.client = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY")) if self.use_cohere else None
        self._embedding_model = None if self.use_cohere else get_shared_embedding_model()

    def _local_score(self, query_embedding: List[float], document: Dict[str, Any], document_embedding: List[float]) -> float:
        similarity = cosine_similarity(query_embedding, document_embedding)
        return (similarity * 0.85) + (float(document.get("fusion_score", 0.0)) * 0.15)

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        """Rerank documents by query relevance and keep source metadata intact."""
        if not documents:
            return []

        limit = min(top_k, len(documents))

        if self.use_cohere and self.client is not None:
            response = self.client.rerank(
                query=query,
                documents=[document["content"] for document in documents],
                model="rerank-english-v2.0",
                top_n=limit,
            )
            reranked: List[Dict[str, Any]] = []
            for result in response.results:
                document = dict(documents[result.index])
                document["rerank_score"] = result.relevance_score
                reranked.append(document)
            return reranked

        query_embedding = list(self._embedding_model.embed([query]))[0].tolist()

        # Retrieval already computed and cached these vectors (vector_store.get_embedding) --
        # only re-embed documents that arrive without one (e.g. hand-built dicts in tests).
        missing = [i for i, document in enumerate(documents) if "embedding" not in document or document.get("embedding") is None]
        fresh_embeddings = (
            embed_texts(self._embedding_model, [documents[i].get("content", "") for i in missing]) if missing else []
        )
        fresh_by_index = dict(zip(missing, fresh_embeddings))
        document_embeddings = [
            document.get("embedding") if "embedding" in document and document.get("embedding") is not None else fresh_by_index[i]
            for i, document in enumerate(documents)
        ]

        reranked = []
        for document, document_embedding in zip(documents, document_embeddings):
            updated = dict(document)
            updated["rerank_score"] = self._local_score(query_embedding, document, document_embedding)
            reranked.append(updated)

        reranked.sort(key=lambda document: document["rerank_score"], reverse=True)
        return reranked[:limit]
