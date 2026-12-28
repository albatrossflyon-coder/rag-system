import math
import re
import sys
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# chromadb/fastembed are runtime dependencies of the real vector store and are not
# needed here: this test patches VectorStore out entirely. Stub only the imports so
# the retriever module can load without installing anything.
try:
    import chromadb  # noqa: F401
except ImportError:
    _chromadb = types.ModuleType("chromadb")
    _chromadb.PersistentClient = lambda *args, **kwargs: None
    sys.modules["chromadb"] = _chromadb
try:
    import fastembed  # noqa: F401
except ImportError:
    _fastembed = types.ModuleType("fastembed")
    _fastembed.TextEmbedding = type("TextEmbedding", (), {})
    sys.modules["fastembed"] = _fastembed

import eval_benchmark as benchmark
from src.ingestion import CorpusLoader, SemanticChunker
from src.retrieval import HybridRetriever

DEMO_CORPUS = REPO_ROOT / "data" / "corpus-demo"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class _FixedVocabEmbedding:
    """Shared-vocabulary variant so every vector has the same dimensions."""

    VOCAB = sorted({
        "revenue", "cost", "gross", "profit", "operating", "expenses", "income",
        "net", "fy2023", "fy2024", "fy2025", "northwind", "meridian", "instruments",
        "job", "company", "remote", "salary", "engineer", "developer", "writing",
    })

    def embed(self, texts):
        vectors = []
        for text in texts:
            terms = Counter(_TOKEN_RE.findall(text.lower()))
            vectors.append([float(terms.get(term, 0)) for term in self.VOCAB])
        return vectors


class _FakeVectorStore:
    """In-memory stand-in for the Chroma-backed store used by HybridRetriever."""

    def __init__(self, collection_name="fake"):
        self.collection_name = collection_name
        self._model = _FixedVocabEmbedding()
        self._embeddings = []

    def index(self, texts, metadatas=None):
        self._embeddings = self._model.embed(texts)

    @staticmethod
    def _cosine(left, right):
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = math.sqrt(sum(a * a for a in left))
        norm_right = math.sqrt(sum(b * b for b in right))
        if not norm_left or not norm_right:
            return 0.0
        return dot / (norm_left * norm_right)

    def rank_all(self, query):
        query_embedding = self._model.embed([query])[0]
        ranked = sorted(
            range(len(self._embeddings)),
            key=lambda index: self._cosine(query_embedding, self._embeddings[index]),
            reverse=True,
        )
        return ranked

    def get_embedding(self, index):
        return self._embeddings[index]


class FinanceSampleCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = benchmark.load_finance_sample(DEMO_CORPUS)
        cls.loader_docs = CorpusLoader(corpus_path=DEMO_CORPUS).load_all()
        cls.chunks = SemanticChunker(chunk_size=1024, overlap=100).chunk_documents(cls.loader_docs)
        # Chroma/fastembed are runtime dependencies, not needed to prove table rows are
        # retrievable: patch only the vector store, keep the real BM25/RRF/hierarchy code.
        with mock.patch("src.retrieval.hybrid_retriever.VectorStore", _FakeVectorStore):
            cls.retriever = HybridRetriever(top_k=5, collection_name="test_finance_sample")
            cls.retriever.index_documents(cls.chunks)

    def test_finance_sample_loads_from_the_public_demo_corpus(self):
        sources = {doc["source"] for doc in self.loader_docs}
        self.assertIn(benchmark.FINANCE_SAMPLE_SOURCE, sources)
        loaded = next(doc for doc in self.loader_docs if doc["source"] == benchmark.FINANCE_SAMPLE_SOURCE)
        self.assertEqual(loaded["content"], self.text)

    def test_finance_sample_is_marked_made_up(self):
        self.assertTrue(benchmark.is_finance_sample_marked_made_up(self.text))
        self.assertFalse(benchmark.is_finance_sample_marked_made_up("Quarterly results were strong."))

    def test_finance_table_has_three_years_and_six_lines(self):
        header, rows = benchmark.parse_markdown_table(self.text)
        self.assertEqual(header, benchmark.FINANCE_TABLE_HEADER)
        self.assertEqual(list(rows), benchmark.FINANCE_TABLE_ROWS)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(len(values) == 3 for values in rows.values()))

    def test_eight_questions_answer_cells_or_simple_sums(self):
        header, rows = benchmark.parse_markdown_table(self.text)
        self.assertEqual(len(benchmark.FINANCE_TABLE_BENCHMARK), 8)
        self.assertTrue(all(case["kind"] in {"cell", "sum"} for case in benchmark.FINANCE_TABLE_BENCHMARK))
        for case in benchmark.FINANCE_TABLE_BENCHMARK:
            self.assertEqual(benchmark.table_question_answer(case, header, rows), case["expected"], case["query"])

    def test_retrieval_finds_the_right_table_rows_for_all_questions(self):
        report = benchmark.run_finance_benchmark(lambda query: self.retriever.retrieve_hybrid(query))
        self.assertEqual(report["source_hit_rate"], 1.0)
        self.assertEqual(report["row_hit_rate"], 1.0)
        for result in report["results"]:
            self.assertEqual(result["top_row"], result["expected_row"], result["query"])


if __name__ == "__main__":
    unittest.main()
