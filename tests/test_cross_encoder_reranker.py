"""Tests for CrossEncoderReranker in src/reranking/cross_encoder_reranker.py"""

from types import ModuleType
import sys

# Stub chromadb and fastembed before any imports that need them
chromadb_stub = ModuleType('chromadb')
sys.modules['chromadb'] = chromadb_stub

fastembed_stub = ModuleType('fastembed')


class _FakeVec(list):
    def tolist(self):
        return list(self)


class _FakeModel:
    def embed(self, texts, **k):
        # Return one 384-dim embedding vector per text
        return [_FakeVec([0.0] * 384) for _ in texts]


fastembed_stub.TextEmbedding = lambda *a, **k: _FakeModel()
sys.modules['fastembed'] = fastembed_stub

import pytest

from src.reranking.cross_encoder_reranker import CrossEncoderReranker


def test_rerank_without_embedding_re_embeds():
    """Test that documents without embedding get re-embedded and reranked."""
    reranker = CrossEncoderReranker(use_cohere=False)
    # Documents without embedding key - should be re-embedded
    documents = [
        {"content": "first document about cars", "source": "doc1.txt", "fusion_score": 0.5},
        {"content": "second document about bikes", "source": "doc2.txt", "fusion_score": 0.3},
    ]
    results = reranker.rerank("where are cars", documents, top_k=2)
    assert len(results) == 2
    # Both should have rerank_score
    assert "rerank_score" in results[0]
    assert "rerank_score" in results[1]


def test_rerank_with_embedding_uses_provided():
    """Test that documents with embedding use the provided embedding."""
    reranker = CrossEncoderReranker(use_cohere=False)
    documents = [
        {"content": "first document", "source": "doc1.txt", "embedding": [0.1] * 384, "fusion_score": 0.5},
        {"content": "second document", "source": "doc2.txt", "embedding": [0.2] * 384, "fusion_score": 0.3},
    ]
    results = reranker.rerank("query", documents, top_k=2)
    assert len(results) == 2
    assert "rerank_score" in results[0]
    assert "rerank_score" in results[1]


def test_rerank_document_with_embedding_none_crashes():
    """TEST: Document with embedding=None should be handled gracefully,
    re-embedded, NOT crash with TypeError."""
    reranker = CrossEncoderReranker(use_cohere=False)
    documents = [
        {"content": "first document", "source": "doc1.txt", "embedding": None, "fusion_score": 0.5},
        {"content": "second document", "source": "doc2.txt", "fusion_score": 0.3},
    ]
    # This should NOT crash - the fault is that it crashes with TypeError
    # The fix should make it re-embed the document with embedding=None
    results = reranker.rerank("query", documents, top_k=2)
    assert len(results) == 2
    assert "rerank_score" in results[0]
    assert "rerank_score" in results[1]


def test_rerank_document_missing_content_and_embedding():
    """TEST: Document missing both content and embedding should be handled."""
    reranker = CrossEncoderReranker(use_cohere=False)
    documents = [
        {"source": "doc1.txt"},  # nothing
    ]
    # This should not crash with KeyError
    results = reranker.rerank("query", documents, top_k=1)
    assert len(results) == 1
    assert "rerank_score" in results[0]
