"""Tests for _stored_metadata() in src/retrieval/vector_store.py."""
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# chromadb and fastembed are not installed in every environment; stub only the
# missing modules so importing vector_store still works (same pattern as
# test_citation_provenance.py).
try:
    import chromadb  # noqa: F401
except ImportError:
    chromadb_stub = types.ModuleType("chromadb")
    chromadb_stub.PersistentClient = object
    sys.modules["chromadb"] = chromadb_stub

try:
    import fastembed  # noqa: F401
except ImportError:
    fastembed_stub = types.ModuleType("fastembed")
    fastembed_stub.TextEmbedding = object
    sys.modules["fastembed"] = fastembed_stub

from src.retrieval.vector_store import VectorStore


class StoredMetadataTests(unittest.TestCase):
    def test_normal_case(self):
        result = VectorStore._stored_metadata(
            "abc123", {"heading": "Alpha", "page_number": 1, "source": "doc.md"}
        )
        self.assertEqual(
            result,
            {"corpus_hash": "abc123", "heading": "Alpha", "page_number": 1, "source": "doc.md"},
        )

    def test_empty_metadata(self):
        self.assertEqual(VectorStore._stored_metadata("abc123", {}), {"corpus_hash": "abc123"})

    def test_none_metadata(self):
        self.assertEqual(VectorStore._stored_metadata("abc123", None), {"corpus_hash": "abc123"})

    def test_none_values_skipped(self):
        result = VectorStore._stored_metadata(
            "abc123", {"heading": None, "page_number": 1, "source": None}
        )
        self.assertEqual(result, {"corpus_hash": "abc123", "page_number": 1})

    def test_non_scalar_omitted(self):
        result = VectorStore._stored_metadata(
            "abc123",
            {"heading": "Alpha", "tags": [1, 2, 3], "meta": {"nested": "val"}, "page_number": 1},
        )
        self.assertEqual(result, {"corpus_hash": "abc123", "heading": "Alpha", "page_number": 1})

    def test_mixed_types(self):
        result = VectorStore._stored_metadata(
            "abc123",
            {"heading": "Alpha", "count": 42, "ratio": 3.14, "active": True, "data": [1, 2], "label": None},
        )
        self.assertEqual(
            result,
            {"corpus_hash": "abc123", "heading": "Alpha", "count": 42, "ratio": 3.14, "active": True},
        )


if __name__ == "__main__":
    unittest.main()