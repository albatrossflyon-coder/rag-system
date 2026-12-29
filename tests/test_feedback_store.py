import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
        self.assertFalse(self.path.exists())



    def test_empty_json_file_does_not_crash(self):
        """An empty or corrupt JSON file should not crash the store."""
        import tempfile, pathlib
        tmpdir = tempfile.mkdtemp()
        path = pathlib.Path(tmpdir) / "feedback.json"
        path.write_text("")  # empty file
        store = FeedbackStore(path)
        self.assertEqual(store._entries, [])
if __name__ == "__main__":
    unittest.main()
