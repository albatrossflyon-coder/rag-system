"""Card 2614: test HybridRetriever._dedup() directly (idle, no network, no keys).

Stubs chromadb / fastembed when missing, before importing the repo's hybrid_retriever.py so no
dependency is downloaded, then tests _dedup against stand-in embeddings shaped like
the real fused ranking the caller passes in.
"""

import sys
import types
import unittest
from unittest.mock import patch

# --- stub heavy deps before any repo import touches them -------------------
_chromadb = types.ModuleType("chromadb")


class _FakeCollection:
    def __init__(self, *a, **k): pass


class _FakeClient:
    def get_or_create_collection(self, *a, **k):
        return _FakeCollection()


_chromadb.PersistentClient = lambda *a, **k: _FakeClient()
try:
    import chromadb  # noqa: F401  (a fake left in place breaks every later test file)
except ImportError:
    sys.modules["chromadb"] = _chromadb

_fastembed = types.ModuleType("fastembed")


class _FakeModel:
    def embed(self, texts, **k):
        return iter([])


_fastembed.TextEmbedding = lambda *a, **k: _FakeModel()
try:
    import fastembed  # noqa: F401
except ImportError:
    sys.modules["fastembed"] = _fastembed

# --- now the real repo import ------------------------------------------
from src.retrieval import vector_store  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402


def _make_retriever(embeddings_by_index, top_k=5):
    with patch.object(vector_store.chromadb, "PersistentClient", _chromadb.PersistentClient):
        retriever = HybridRetriever(top_k=top_k, collection_name="dedup_test_only")
    retriever.documents = [{"source": f"doc{i}.md"} for i in range(len(embeddings_by_index))]
    retriever.vector_store._embeddings = list(embeddings_by_index)
    return retriever


class DedupTests(unittest.TestCase):
    def test_normal_case_keeps_distinct_chunks(self):
        emb_a = [1.0, 0.0, 0.0]
        emb_b = [0.0, 1.0, 0.0]   # orthogonal -> kept
        emb_c = [1.0, 0.0, 0.0]   # identical to a -> dropped
        retriever = _make_retriever([emb_a, emb_b, emb_c])
        kept = retriever._dedup([0, 1, 2])
        self.assertEqual(kept, [0, 1])

    def test_empty_input_returns_empty(self):
        retriever = _make_retriever([[1.0, 0.0]])
        self.assertEqual(retriever._dedup([]), [])

    def test_missing_input_handled_gracefully(self):
        """None input should not crash; old code raises TypeError."""
        retriever = _make_retriever([[1.0, 0.0]])
        result = retriever._dedup(None)
        self.assertEqual(result, [])

    def test_broken_input_handled_gracefully(self):
        """Out-of-range index should not crash; old code raises IndexError."""
        retriever = _make_retriever([[1.0, 0.0]])
        result = retriever._dedup([0, 999])
        self.assertEqual(result, [0])

    def test_at_threshold_is_deduplicated(self):   # the >= branch drops
        emb_a = [1.0, 0.0, 0.0]
        emb_b = [1.0, 0.0, 0.0]   # similarity 1.0 >= 0.95
        retriever = _make_retriever([emb_a, emb_b])
        kept = retriever._dedup([0, 1])
        self.assertEqual(kept, [0])

    def test_below_threshold_is_kept(self):   # the < branch keeps
        emb_a = [1.0, 0.0, 0.0]
        emb_b = [0.94, 0.34, 0.0]  # similarity ~0.94 < 0.95
        retriever = _make_retriever([emb_a, emb_b])
        kept = retriever._dedup([0, 1])
        self.assertEqual(kept, [0, 1])

    def test_dedup_preserves_score_order(self):
        # highest-scored copy first; lower-scored duplicates dropped
        emb_a2 = [1.0, 0.0]   # duplicate of index 1's content
        emb_a = [1.0, 0.0]
        emb_b = [0.0, 1.0]
        retriever = _make_retriever([emb_a2, emb_a, emb_b])
        kept = retriever._dedup([0, 1, 2])
        self.assertEqual(kept, [0, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
