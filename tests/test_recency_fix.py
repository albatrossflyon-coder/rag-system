"""Tests for the _recency_multiplier fix in HybridRetriever."""

import inspect
import time
import math
import unittest
from src.retrieval.hybrid_retriever import HybridRetriever


class TestRecencyMultiplierFix(unittest.TestCase):
    """Verify that _recency_multiplier uses the correct condition."""

    def test_source_code_has_correct_condition(self):
        """Verify _recency_multiplier uses 'if modified_at is None' not 'if not modified_at'."""
        source = inspect.getsource(HybridRetriever._recency_multiplier)
        self.assertIn("if modified_at is None", source)
        self.assertNotIn("if not modified_at", source)

    def test_none_returns_one(self):
        """None modified_at should return 1.0."""
        retriever = HybridRetriever(top_k=3, use_pinecone=False)
        result = retriever._recency_multiplier(None)
        self.assertEqual(result, 1.0)

    def test_recent_timestamp_computes_boost(self):
        """A recent timestamp should compute a recency boost > 1.0."""
        retriever = HybridRetriever(top_k=3, use_pinecone=False)
        one_day_ago = time.time() - 86400  # 1 day in seconds
        result = retriever._recency_multiplier(one_day_ago)
        expected = 1.0 + 0.2 * math.exp(-1 / 90)
        self.assertAlmostEqual(result, expected, places=4)


if __name__ == "__main__":
    unittest.main()
