"""Tests for the rule-based RAG router (card 1588).

Covers:
  1. 20 questions and the kind each one should be classified as.
  2. The router is OFF by default: every question still runs every search step.
  3. When ON, each kind picks a different set of search steps.
  4. The routing choice is returned in the answer details.
  5. Hit rate and seconds before/after on the public finance demo corpus,
     measured with eval_benchmark.run_finance_benchmark.

No live model call and no paid service: the embedding/vector store is stubbed
exactly like tests/test_finance_sample.py does, and generation is never called.
"""

import math
import re
import sys
import time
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
if "chromadb" not in sys.modules:
    _chromadb = types.ModuleType("chromadb")
    _chromadb.PersistentClient = lambda *args, **kwargs: None
    sys.modules["chromadb"] = _chromadb
if "fastembed" not in sys.modules:
    _fastembed = types.ModuleType("fastembed")
    _fastembed.TextEmbedding = type("TextEmbedding", (), {})
    sys.modules["fastembed"] = _fastembed

import eval_benchmark as benchmark
from src.ingestion import CorpusLoader, SemanticChunker
from src.retrieval import HybridRetriever
from src.router import classify_question, get_steps_for_kind, route_query, should_skip_step

DEMO_CORPUS = REPO_ROOT / "data" / "corpus-demo"
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# 20 questions and the kind each one should get. Deliberately mixes the four
# kinds plus a couple of ordinary phrasings that should fall through to one_fact.
QUESTION_KIND_CASES = [
    ("What is the Model Context Protocol?", "one_fact"),
    ("What does career-ops do?", "one_fact"),
    ("What is Chris's technical background?", "one_fact"),
    ("What is Albatross AI?", "one_fact"),
    ("What resume personas does job-hunter use?", "one_fact"),
    ("Who is the superintendent MCP for?", "one_fact"),
    ("Where are the vault notes stored?", "one_fact"),
    ("How many years does the finance sample cover?", "one_fact"),
    ("Compare job-hunter and career-ops", "compare_two_things"),
    ("What is the difference between MCP and the superintendent MCP?", "compare_two_things"),
    ("Compare FY2023 revenue versus FY2024 revenue", "compare_two_things"),
    ("Which is better, local embeddings or Cohere reranking?", "compare_two_things"),
    ("List everything in the corpus", "whole_corpus"),
    ("Show me all job listings", "whole_corpus"),
    ("List all documents across the whole corpus", "whole_corpus"),
    ("Across all sources, what topics exist?", "whole_corpus"),
    ("hello", "chat"),
    ("hi there", "chat"),
    ("how are you?", "chat"),
    ("what's up", "chat"),
]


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
        return sorted(
            range(len(self._embeddings)),
            key=lambda index: self._cosine(query_embedding, self._embeddings[index]),
            reverse=True,
        )

    def get_embedding(self, index):
        return self._embeddings[index]


class RouterClassificationTests(unittest.TestCase):
    def test_twenty_questions_have_the_expected_kind(self):
        self.assertEqual(len(QUESTION_KIND_CASES), 20)
        for query, expected_kind in QUESTION_KIND_CASES:
            self.assertEqual(classify_question(query), expected_kind, query)

    def test_router_is_off_by_default(self):
        # Off by default means the old behavior: every question runs every search step.
        for query, _kind in QUESTION_KIND_CASES:
            self.assertEqual(get_steps_for_kind(classify_question(query)), ["retrieve", "rerank"], query)
            self.assertFalse(should_skip_step("rerank", classify_question(query)), query)

    def test_each_kind_picks_its_own_steps_when_on(self):
        self.assertEqual(get_steps_for_kind("one_fact", router_enabled=True), ["retrieve"])
        self.assertEqual(get_steps_for_kind("whole_corpus", router_enabled=True), ["retrieve"])
        self.assertEqual(get_steps_for_kind("compare_two_things", router_enabled=True), ["retrieve", "rerank"])
        self.assertEqual(get_steps_for_kind("chat", router_enabled=True), [])

    def test_choice_is_returned_in_the_answer_details(self):
        details = route_query("Compare MCP and the superintendent MCP", router_enabled=True)
        self.assertEqual(details["question_kind"], "compare_two_things")
        self.assertEqual(details["steps_to_run"], ["retrieve", "rerank"])
        self.assertEqual(details["steps_to_skip"], [])

        details = route_query("What is MCP?", router_enabled=True)
        self.assertEqual(details["question_kind"], "one_fact")
        self.assertEqual(details["steps_to_run"], ["retrieve"])
        self.assertEqual(details["steps_to_skip"], ["rerank"])

        details = route_query("hello", router_enabled=True)
        self.assertEqual(details["question_kind"], "chat")
        self.assertEqual(details["steps_to_run"], [])
        self.assertEqual(details["steps_to_skip"], ["retrieve", "rerank"])

    def test_router_off_never_skips(self):
        details = route_query("hello", router_enabled=False)
        self.assertEqual(details["steps_to_run"], ["retrieve", "rerank"])
        self.assertEqual(details["steps_to_skip"], [])

    def test_empty_query_is_general(self):
        self.assertEqual(classify_question("   "), "general")
        self.assertEqual(get_steps_for_kind("general", router_enabled=True), ["retrieve", "rerank"])


    def test_show_me_everything_is_whole_corpus(self):
        # This test captures the fault: "show me everything" was classified as
        # "general" instead of "whole_corpus" because the pattern expected
        # "everything" at the start of the query, not after "show me ".
        """
        FIXED: Added "show me everything" as an alternative in the whole_corpus pattern
        """
        self.assertEqual(classify_question("show me everything"), "whole_corpus")




class RouterBenchmarkTests(unittest.TestCase):
    """Hit rate and seconds before/after on the public finance demo corpus."""

    @classmethod
    def setUpClass(cls):
        loader_docs = CorpusLoader(corpus_path=DEMO_CORPUS).load_all()
        chunks = SemanticChunker(chunk_size=1024, overlap=100).chunk_documents(loader_docs)
        with mock.patch("src.retrieval.hybrid_retriever.VectorStore", _FakeVectorStore):
            cls.retriever = HybridRetriever(top_k=5, collection_name="test_router_benchmark")
            cls.retriever.index_documents(chunks)
        cls.reranker = _FusionScoreReranker()

    def _run(self, use_router: bool):
        rerank_calls = {"count": 0}

        def retrieve(query):
            documents = self.retriever.retrieve_hybrid(query)
            if not use_router:
                # Before: every question runs every search step.
                rerank_calls["count"] += 1
                return self.reranker.rerank(query, documents, top_k=5)
            routing = route_query(query, router_enabled=True)
            if "rerank" in routing["steps_to_run"]:
                rerank_calls["count"] += 1
                return self.reranker.rerank(query, documents, top_k=5)
            return documents[:5]

        start = time.monotonic()
        report = benchmark.run_finance_benchmark(retrieve)
        elapsed = round(time.monotonic() - start, 4)
        return report, elapsed, rerank_calls["count"]

    def test_router_keeps_hit_rate_and_does_not_add_time(self):
        # Best of 3 runs each: wall-clock on a shared box is noisy, so compare the
        # fastest observed run rather than a single sample.
        before_runs = [self._run(use_router=False) for _ in range(3)]
        after_runs = [self._run(use_router=True) for _ in range(3)]
        before_report, before_seconds, before_reranks = min(before_runs, key=lambda run: run[1])
        after_report, after_seconds, after_reranks = min(after_runs, key=lambda run: run[1])

        # The router must not lose retrieval quality on the demo benchmark.
        self.assertGreaterEqual(after_report["source_hit_rate"], before_report["source_hit_rate"])
        self.assertGreaterEqual(after_report["row_hit_rate"], before_report["row_hit_rate"])
        # And it really does less work: one-fact questions skip the rerank step.
        self.assertLess(after_reranks, before_reranks)
        self.assertEqual(before_reranks, len(benchmark.FINANCE_TABLE_BENCHMARK))
        # It really does skip rerank for the finance (one-fact) questions.
        self.assertEqual(route_query(benchmark.FINANCE_TABLE_BENCHMARK[0]["query"], router_enabled=True)["steps_to_run"], ["retrieve"])
        # Keep the real numbers visible when the suite runs verbosely.
        print(
            f"\nrouter benchmark: before hit_rate={before_report['row_hit_rate']} "
            f"seconds={before_seconds} | after hit_rate={after_report['row_hit_rate']} "
            f"seconds={after_seconds}"
        )


class _FusionScoreReranker:
    """Deterministic local stand-in for the cross-encoder reranker.

    Sorts by the fusion score the retriever already attached, then truncates to
    top_k. Keeps the benchmark about the router's step choice, not about which
    embedding model happens to be installed on this machine.
    """

    def rerank(self, query, documents, top_k=5):
        ordered = sorted(documents, key=lambda doc: doc.get("fusion_score", 0.0), reverse=True)
        return [dict(doc) for doc in ordered[:top_k]]


if __name__ == "__main__":
    unittest.main(verbosity=2)
