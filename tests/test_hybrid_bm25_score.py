"""Tests for HybridRetriever._bm25_score().

Only caller: retrieve_hybrid(), which calls _tokenize(query) and passes each
doc index 0..len(documents).

VectorStore is fully stubbed before hybrid_retriever is imported so no
fastembed model download or Chroma client is needed. BM25 state is built by
the real index_documents() so the inputs match what the caller sends.
"""

import math
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeModel:
    def embed(self, texts, batch_size=None):
        return [[0.0] * 4 for _ in texts]


class _FakeVectorStore:
    def __init__(self, collection_name="rag_corpus", persist_dir=None):
        self._embeddings = []

    def index(self, texts, metadatas=None):
        self._embeddings = [[0.0] * 4 for _ in texts]

    def rank_all(self, query):
        return list(range(len(self._embeddings)))

    def get_embedding(self, index):
        return self._embeddings[index] if 0 <= index < len(self._embeddings) else [0.0] * 4


def _fake_cosine_similarity(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


def _fake_embed_texts(model, texts):
    return [[0.0] * 4 for _ in texts]


_vs_stub = types.ModuleType("src.retrieval.vector_store")
_vs_stub.TextEmbedding = _FakeModel
_vs_stub.VectorStore = _FakeVectorStore
_vs_stub.cosine_similarity = _fake_cosine_similarity
_vs_stub.get_shared_embedding_model = lambda: _FakeModel()
_vs_stub.embed_texts = _fake_embed_texts
sys.modules["src.retrieval.vector_store"] = _vs_stub

from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402


def _make_retriever(documents):
    """Build a retriever through the real index_documents()."""
    retriever = HybridRetriever()
    retriever.index_documents(documents)
    return retriever


class Bm25ScoreTests(unittest.TestCase):
    def test_normal_case_scores_matching_terms(self):
        # doc 0 has "apple" twice; doc 1 has "apple" once.
        # doc 0 should score strictly higher than doc 1 for query "apple".
        retriever = _make_retriever([
            {"source": "a.md", "content": "apple apple"},
            {"source": "b.md", "content": "apple banana"},
            {"source": "c.md", "content": "banana"},
        ])
        terms = retriever._tokenize("apple")
        score0 = retriever._bm25_score(terms, 0)
        score1 = retriever._bm25_score(terms, 1)
        self.assertGreater(score0, 0.0)
        self.assertGreater(score0, score1)

    def test_term_absent_from_doc_scores_zero(self):
        # doc 1 contains no "apple", so its score for "apple" is 0.
        retriever = _make_retriever([
            {"source": "a.md", "content": "apple apple"},
            {"source": "b.md", "content": "fig fig fig"},
        ])
        self.assertEqual(retriever._bm25_score(retriever._tokenize("apple"), 1), 0.0)

    def test_empty_query_terms_scores_zero(self):
        # No terms: score must be 0.0 without raising.
        retriever = _make_retriever([
            {"source": "a.md", "content": "apple banana"},
        ])
        self.assertEqual(retriever._bm25_score([], 0), 0.0)
        # Real tokenizer of a punctuation-only query yields no terms.
        self.assertEqual(retriever._bm25_score(retriever._tokenize("!!!"), 0), 0.0)

    def test_unknown_term_not_in_idf_scores_zero(self):
        # A term never seen in the corpus has no IDF entry; .get(term, 0.0)
        # makes it contribute nothing rather than raising.
        retriever = _make_retriever([
            {"source": "a.md", "content": "apple"},
        ])
        self.assertEqual(retriever._bm25_score(["never_indexed_term"], 0), 0.0)

    def test_longer_document_is_penalized(self):
        # BM25 length normalization: the same single matching term scores
        # lower in a much longer document than in a short one.
        retriever = _make_retriever([
            {"source": "short.md", "content": "needle"},
            {"source": "long.md", "content": "needle " + "filler " * 200},
        ])
        terms = retriever._tokenize("needle")
        self.assertLess(retriever._bm25_score(terms, 1), retriever._bm25_score(terms, 0))


if __name__ == "__main__":
    unittest.main()
