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
        # Deterministic vectors: similar queries (shared prefix) match, dissimilar ones do not.
        vectors = []
        for text in texts:
            # Use first 8 chars to create a position-dependent value so
            # "how do I configure" vs "how do I set up" remain similar (both start "how do i")
            # while "how do I..." vs "what is my favorite..." are not.
            prefix = (text or "").lower()[:8]
            base = [0.0] * 64
            for i, ch in enumerate(prefix):
                base[i] = ord(ch)
            base[0] = 1.0  # common anchor so similar prefixes stay close
            vectors.append(_FakeVec(base))
        return vectors


_fastembed.TextEmbedding = lambda *a, **k: _FakeModel()
sys.modules["fastembed"] = _fastembed

from src.retrieval import FeedbackStore


class FeedbackStoreTests(unittest.TestCase):
    def setUp(self):
        # Force vector_store.get_shared_embedding_model to return this test's
        # model directly, not a stale one from another test module in the session.
        from src.retrieval import vector_store as vs
        self._model = _FakeModel()
        self._orig_gsem = vs.get_shared_embedding_model
        vs.get_shared_embedding_model = lambda: self._model
        # feedback_store imports get_shared_embedding_model by name, so patch that too.
        import src.retrieval.feedback_store as fs
        self._orig_fs_gsem = fs.get_shared_embedding_model
        fs.get_shared_embedding_model = lambda: self._model
        self._tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self._tmpdir.name) / "feedback.json"

    def tearDown(self):
        from src.retrieval import vector_store as vs
        vs.get_shared_embedding_model = self._orig_gsem
        import src.retrieval.feedback_store as fs
        fs.get_shared_embedding_model = self._orig_fs_gsem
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
