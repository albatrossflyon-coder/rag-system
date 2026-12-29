"""Tests for the public-corpus RAG benchmark in eval_benchmark.py.

Importing eval_benchmark must not pull in the chromadb/fastembed retrieval
stack, so the structure and scoring helpers are checked as pure Python.
"""
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_benchmark


ALLOWED_SOURCE_PREFIXES = (
    "data/corpus-demo/",
    "data/corpus/mcp-protocol.md",
    "data/corpus/superintendent-mcp.md",
)
EXPECTED_GROUPS = {
    "one_fact": 14,
    "two_documents": 10,
    "pay_figures": 8,
    "no_answer": 8,
}


def test_question_count_is_40():
    assert len(eval_benchmark.BENCHMARK) == 40


def test_group_counts():
    counts = Counter(q["group"] for q in eval_benchmark.BENCHMARK)
    assert counts == Counter(EXPECTED_GROUPS)


def test_unique_queries():
    queries = [q["query"] for q in eval_benchmark.BENCHMARK]
    assert len(set(queries)) == len(queries)


def test_every_question_has_group_and_source_list():
    for question in eval_benchmark.BENCHMARK:
        assert question["group"] in EXPECTED_GROUPS
        assert isinstance(question["expected_sources"], list)


def test_sources_exist_and_are_public():
    for question in eval_benchmark.BENCHMARK:
        for source in question["expected_sources"]:
            assert source.startswith(ALLOWED_SOURCE_PREFIXES), source
            assert (REPO_ROOT / source).is_file(), source


def test_no_answer_sources_empty():
    no_answer = [q for q in eval_benchmark.BENCHMARK if q["group"] == "no_answer"]
    assert len(no_answer) == 8
    assert all(q["expected_sources"] == [] for q in no_answer)


def test_two_document_questions_require_two_distinct_sources():
    two_docs = [q for q in eval_benchmark.BENCHMARK if q["group"] == "two_documents"]
    assert len(two_docs) == 10
    for question in two_docs:
        sources = question["expected_sources"]
        assert len(sources) == 2
        assert len(set(sources)) == 2


def test_retrieval_hit_requires_every_expected_source():
    first = "data/corpus/mcp-protocol.md"
    second = "data/corpus/superintendent-mcp.md"
    assert eval_benchmark._retrieval_hit([first], {"mcp-protocol.md"})
    assert eval_benchmark._retrieval_hit([first, second], {"mcp-protocol.md#2", "superintendent-mcp.md#1"})
    assert not eval_benchmark._retrieval_hit([first, second], {"mcp-protocol.md#2"})
    assert not eval_benchmark._retrieval_hit([], {"mcp-protocol.md"})


def test_benchmark_groups_uses_question_field():
    assert not hasattr(eval_benchmark, "BENCHMARK_GROUPS")
    groups = eval_benchmark.get_benchmark_groups()
    assert set(groups) == set(EXPECTED_GROUPS)
    assert {name: len(items) for name, items in groups.items()} == EXPECTED_GROUPS


class _Stack:
    """Finds only the MCP protocol file, whatever is asked."""
    retriever = type("R", (), {"retrieve_hybrid": staticmethod(lambda q: [{"source": "mcp-protocol.md"}])})
    reranker = type("K", (), {"rerank": staticmethod(lambda q, docs, top_k: docs)})


def test_retrieval_only_counts_answerable_questions_and_names_misses():
    out = eval_benchmark.run_retrieval_only(_Stack())
    assert out["asked"] == 32
    assert out["hits"] == 5
    assert "no_answer" not in out["groups"]
    assert len(out["groups"]["two_documents"]["missed"]) == 10


def test_source_matches_whole_file_name_only():
    same = eval_benchmark._source_matches
    assert same("data/corpus/mcp-protocol.md", "mcp-protocol.md")
    assert same("data/corpus/mcp-protocol.md", "data/corpus/mcp-protocol.md#3")
    assert not same("data/corpus/mcp-protocol.md", "some-other-mcp-protocol.md")
