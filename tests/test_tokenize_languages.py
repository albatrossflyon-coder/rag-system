"""Card 5844: language-aware tokenization for the hybrid word search.

Stubs chromadb and fastembed when they are missing so the retriever module can
load without installing anything.
"""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

if "chromadb" not in sys.modules and importlib.util.find_spec("chromadb") is None:
    _chromadb = types.ModuleType("chromadb")
    _chromadb.PersistentClient = lambda *args, **kwargs: None
    sys.modules["chromadb"] = _chromadb

if "fastembed" not in sys.modules and importlib.util.find_spec("fastembed") is None:
    _fastembed = types.ModuleType("fastembed")
    _fastembed.TextEmbedding = type("TextEmbedding", (), {})
    sys.modules["fastembed"] = _fastembed

from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402


class _FakeVectorStore:
    """In-memory stand-in that leaves lexical ranking as the only signal."""

    def __init__(self, collection_name="fake"):
        self.collection_name = collection_name
        self._embeddings = []

    def index(self, texts, metadatas=None):
        self._embeddings = [[1.0, 0.0] if index % 2 == 0 else [0.0, 1.0] for index in range(len(texts))]

    def rank_all(self, query):
        return []

    def get_embedding(self, index):
        return self._embeddings[index]


class TokenizerLanguageTests(unittest.TestCase):
    def test_cpp_and_csharp_stay_on_their_letters(self):
        self.assertEqual(HybridRetriever._tokenize("C++ and C#"), ["c++", "and", "c#"])
        self.assertEqual(HybridRetriever._tokenize("F#"), ["f#"])

    def test_accents_are_removed(self):
        self.assertEqual(HybridRetriever._tokenize("Zürich café"), ["zurich", "cafe"])

    def test_chinese_and_japanese_runs_become_overlapping_pairs(self):
        self.assertEqual(HybridRetriever._tokenize("東京の仕事"), ["東京", "京の", "の仕", "仕事"])
        self.assertEqual(HybridRetriever._tokenize("東京の仕"), ["東京", "京の", "の仕"])
        self.assertEqual(HybridRetriever._tokenize("東"), ["東"])

    def test_plain_english_tokens_are_unchanged(self):
        self.assertEqual(HybridRetriever._tokenize("node.js 3.11"), ["node", "js", "3", "11"])
        self.assertEqual(HybridRetriever._tokenize("snake_case"), ["snake_case"])
        self.assertEqual(HybridRetriever._tokenize("# Title"), ["title"])
        self.assertEqual(HybridRetriever._tokenize(""), [])

    def test_letters_of_other_alphabets_are_kept(self):
        self.assertEqual(HybridRetriever._tokenize("Привет мир"), ["привет", "мир"])
        self.assertEqual(HybridRetriever._tokenize("Ελληνικά"), ["ελληνικα"])

    def test_csharp_question_ranks_csharp_text_first(self):
        documents = [
            {
                "source": "c.md",
                "content": "C is a compiled language used for systems programming.",
            },
            {
                "source": "csharp.md",
                "content": "C# is a language used with the .NET runtime.",
            },
        ]
        with patch("src.retrieval.hybrid_retriever.VectorStore", _FakeVectorStore):
            retriever = HybridRetriever(top_k=2, collection_name="tokenize_languages_test")
            retriever.index_documents(documents)
            results = retriever.retrieve_hybrid("C#")

        self.assertEqual(results[0]["source"], "csharp.md")


if __name__ == "__main__":
    unittest.main(verbosity=2)
