import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Stub chromadb and fastembed so src.retrieval can import without the real packages
_chromadb = types.ModuleType("chromadb")


class _FakeCollection:
    def __init__(self, *a, **k):
        pass


class _FakeClient:
    def get_or_create_collection(self, *a, **k):
        return _FakeCollection()


_chromadb.PersistentClient = lambda *a, **k: _FakeClient()
sys.modules["chromadb"] = _chromadb

_fastembed = types.ModuleType("fastembed")


class _FakeVec(list):
    def tolist(self):
        return list(self)


class _FakeModel:
    def embed(self, texts, **k):
        # Deterministic vectors so similar queries match and dissimilar ones do not.
        vectors = []
        for text in texts:
            if text.startswith("how do I"):
                base = [1.0, 0.5] + [0.0] * 62
            else:
                base = [-1.0, 0.1] + [0.0] * 62
            vectors.append(_FakeVec(base))
        return vectors


_fastembed.TextEmbedding = lambda *a, **k: _FakeModel()
sys.modules["fastembed"] = _fastembed

from src.retrieval import FeedbackStore


class FeedbackStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self._tmpdir.name) / "feedback.json"

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_empty_store_has_no_boost_sources(self):
        store = FeedbackStore(self.path)
        self.assertEqual(store.find_boost_sources("anything"), set())

    def test_similar_query_gets_resolved_sources(self):
        store = FeedbackStore(self.path)
        store.record_resolution("how do I configure the deployment pipeline", ["deploy-guide.md"])
        boosted = store.find_boost_sources("how do I set up the deployment pipeline")
        self.assertIn("deploy-guide.md", boosted)

    def test_dissimilar_query_gets_no_boost(self):
        store = FeedbackStore(self.path)
        store.record_resolution("how do I configure the deployment pipeline", ["deploy-guide.md"])
        boosted = store.find_boost_sources("what is my favorite recipe for banana bread")
        self.assertEqual(boosted, set())

    def test_persists_across_instances(self):
        store = FeedbackStore(self.path)
        store.record_resolution("how do I configure the deployment pipeline", ["deploy-guide.md"])

        reloaded = FeedbackStore(self.path)
        boosted = reloaded.find_boost_sources("how do I set up the deployment pipeline")
        self.assertIn("deploy-guide.md", boosted)

    def test_no_sources_is_a_noop(self):
        store = FeedbackStore(self.path)
        store.record_resolution("some query", [])
        self.assertTrue(self.path.exists())


if __name__ == "__main__":
    unittest.main()
