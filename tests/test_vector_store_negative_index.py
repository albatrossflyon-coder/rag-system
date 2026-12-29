"""Test that get_embedding raises IndexError for invalid indices."""
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# The production embedding stack is optional in this environment. Stub only the
# missing modules so importing the real modules under test still works.
try:
    import chromadb  # noqa: F401
except ImportError:
    chromadb_stub = types.ModuleType("chromadb")
    chromadb_stub.PersistentClient = lambda path: type(
        "_FakePersistentClient", (), {
            "collections": {},
            "get_or_create_collection": lambda self, name: type(
                "_FakeCollection", (), {
                    "count": lambda self: len(self._records) if hasattr(self, "_records") else 0,
                    "get": lambda self, **kwargs: {"metadatas": [], "embeddings": []},
                    "add": lambda self, **_: None,
                    "delete": lambda self, **_: None,
                    "update": lambda self, **_: None,
                })(),
        })()
    sys.modules["chromadb"] = chromadb_stub

try:
    import fastembed  # noqa: F401
except ImportError:
    fastembed_stub = types.ModuleType("fastembed")
    fastembed_stub.TextEmbedding = type(
        "_FakeTextEmbedding",
        (), {
            "__init__": lambda self, *args, **kwargs: None,
            "embed": lambda self, texts, batch_size=None: [
                [0.1, 0.2, 0.3] for _ in texts
            ],
        },
    )
    sys.modules["fastembed"] = fastembed_stub

from src.retrieval import vector_store as vector_store_module


class TestVectorStoreNegativeIndex:
    """Test that get_embedding rejects invalid document indices."""

    def test_get_embedding_negative_index_raises(self):
        """get_embedding(-1) should raise IndexError, not silently return last embedding."""
        store = vector_store_module.VectorStore(collection_name="test_neg_idx")
        store.index(["doc_a", "doc_b", "doc_c"])
        try:
            store.get_embedding(-1)
            assert False, "Expected IndexError for negative index"
        except IndexError:
            pass  # Expected

    def test_get_embedding_out_of_range_raises(self):
        """get_embedding(index>=len) should raise IndexError."""
        store = vector_store_module.VectorStore(collection_name="test_oob")
        store.index(["doc_x", "doc_y"])
        try:
            store.get_embedding(5)
            assert False, "Expected IndexError for out-of-range index"
        except IndexError:
            pass  # Expected

    def test_get_embedding_valid_index_works(self):
        """get_embedding with valid index should return the embedding."""
        store = vector_store_module.VectorStore(collection_name="test_valid")
        store.index(["first", "second", "third"])
        embedding = store.get_embedding(1)
        assert embedding is not None
        assert len(embedding) > 0
