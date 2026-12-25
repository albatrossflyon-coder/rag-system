"""Tests for cosine_similarity() in src/retrieval/vector_store.py.

Callers send equal-length float embedding vectors (the reranker, feedback
store, hybrid retriever dedup and citation checker all compare embeddings).
This file loads the function straight from its file because the vector store
module imports the optional chromadb/fastembed stack at module level; those
modules are stubbed only when they are not installed.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import chromadb  # noqa: F401
except ImportError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

try:
    import fastembed  # noqa: F401
except ImportError:
    fastembed_stub = types.ModuleType("fastembed")
    fastembed_stub.TextEmbedding = object
    sys.modules["fastembed"] = fastembed_stub


def _load_cosine_similarity():
    path = REPO_ROOT / "src" / "retrieval" / "vector_store.py"
    spec = importlib.util.spec_from_file_location("_cosine_similarity_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cosine_similarity


cosine_similarity = _load_cosine_similarity()


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_vectors_score_one(self):
        self.assertAlmostEqual(cosine_similarity([0.25, -0.5, 1.0], [0.25, -0.5, 1.0]), 1.0)

    def test_orthogonal_vectors_score_zero(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_opposite_vectors_score_minus_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]), -1.0)

    def test_known_angle_matches_hand_computed_value(self):
        # [3, 4] . [4, 3] = 24, both norms are 5, so 24 / 25 = 0.96.
        self.assertAlmostEqual(cosine_similarity([3.0, 4.0], [4.0, 3.0]), 0.96)

    def test_embedding_sized_vectors_are_scale_invariant(self):
        # bge-small embeddings are 384 floats; scaling a vector must not change its angle.
        embedding = [((index % 17) - 8) / 17.0 for index in range(384)]
        scaled = [2.5 * value for value in embedding]
        self.assertAlmostEqual(cosine_similarity(embedding, embedding), 1.0)
        self.assertAlmostEqual(cosine_similarity(embedding, scaled), 1.0)

    def test_empty_vectors_score_zero(self):
        self.assertEqual(cosine_similarity([], []), 0.0)

    def test_empty_against_nonempty_scores_zero(self):
        self.assertEqual(cosine_similarity([], [0.1, 0.2]), 0.0)

    def test_zero_vector_scores_zero(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0)
        self.assertEqual(cosine_similarity([1.0, 2.0], [0.0, 0.0]), 0.0)

    def test_both_zero_vectors_score_zero(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [0.0, 0.0]), 0.0)

    def test_mismatched_lengths_raise_instead_of_silently_truncating(self):
        # zip() would use only the first two values while the norms use all
        # three, so the old function returned a made-up 1.0 here.
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0])

    def test_non_numeric_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            cosine_similarity(["not-a-number"], [1.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
