"""Tests for the run_benchmark() orchestration in eval_benchmark.py.

The stack methods and the verification helpers are stand-ins shaped like the
real caller's objects, so these tests stay fast and never load the retrieval
or embedding stack.
"""
import sys
import types
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eval_benchmark


CONFIDENCE_STATES = (
    "high_confidence",
    "medium_confidence",
    "insufficient_evidence",
    "conflicting_evidence",
    "stale_evidence",
)


def _citation_check(answer, context):
    if "[Source:" not in answer:
        return {"checked": 0, "supported": 0, "flagged": [], "citations": []}
    unsupported = "[Unsupported" in answer
    citation = {"claim": "claim", "source": "stand-in.md", "supported": not unsupported, "stale": False}
    return {
        "checked": 1,
        "supported": 0 if unsupported else 1,
        "flagged": [citation] if unsupported else [],
        "citations": [citation],
    }


def _assess_confidence(answer, context, citation_check, conflicts):
    if not context or "I don't have information" in answer:
        return "insufficient_evidence"
    for state in CONFIDENCE_STATES:
        if state in answer:
            return state
    return "medium_confidence"


def _install_verification(monkeypatch, verify_citations=_citation_check, assess_confidence=_assess_confidence):
    module = types.ModuleType("src.verification")
    module.verify_citations = verify_citations
    module.parse_conflicts = lambda answer: []
    module.assess_confidence = assess_confidence
    monkeypatch.setitem(sys.modules, "src.verification", module)


class _Retriever:
    def __init__(self, documents_by_query):
        self.documents_by_query = documents_by_query

    def retrieve_hybrid(self, query):
        return list(self.documents_by_query.get(query, []))


class _Reranker:
    def rerank(self, query, documents, top_k):
        return list(documents)[:top_k]


class _Generator:
    def __init__(self, responses=None, default_response=None):
        self.responses = responses or {}
        self.default_response = default_response or {"answer": "", "usage": {}}

    def generate(self, query, documents):
        if not documents:
            raise ValueError("No retrieved context is available to answer from.")
        if query in self.responses:
            return self.responses[query]
        return self.default_response


def _stack(documents_by_query=None, responses=None, default_response=None):
    return SimpleNamespace(
        retriever=_Retriever(documents_by_query or {}),
        reranker=_Reranker(),
        generator=_Generator(responses, default_response),
    )


def _doc(source, content="stand-in passage"):
    return {"source": source, "content": content}


def test_normal_benchmark_run_reports_real_metrics(monkeypatch):
    _install_verification(monkeypatch)

    documents_by_query = {}
    responses = {}
    for case in eval_benchmark.BENCHMARK:
        sources = case["expected_sources"]
        if sources:
            documents_by_query[case["query"]] = [_doc(Path(source).name + "#1") for source in sources]
            first_source = Path(sources[0]).name
            responses[case["query"]] = {
                "answer": f"The answer is supported [Source: {first_source}]",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        else:
            documents_by_query[case["query"]] = [_doc("unrelated-demo.md#1")]
            responses[case["query"]] = {
                "answer": "I don't have information on this in the provided context.",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }

    result = eval_benchmark.run_benchmark(_stack(documents_by_query, responses))

    assert result["total_queries"] == len(eval_benchmark.BENCHMARK)
    assert result["retrieval_hit_rate"] == 1.0
    assert result["avg_retrieval_precision"] == 1.0
    assert result["citation_support_rate"] == 1.0
    assert result["hallucination_rate"] == 0.0
    assert result["avg_input_tokens"] == 10.0
    assert result["avg_output_tokens"] == 5.0
    assert result["avg_latency_seconds"] >= 0.0
    assert sum(result["confidence_distribution"].values()) == result["total_queries"]
    assert all(set(item) == {
        "query", "expected_sources", "retrieval_hit", "retrieval_precision",
        "confidence", "citations_checked", "citations_supported",
        "citations_flagged", "input_tokens", "output_tokens",
        "latency_seconds", "group",
    } for item in result["results"])


def test_empty_retrieval_is_recorded_instead_of_crashing(monkeypatch):
    _install_verification(monkeypatch)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "no chunks found", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
    ])

    result = eval_benchmark.run_benchmark(_stack({"no chunks found": []}, {"no chunks found": {"answer": "unused"}}))

    assert result["total_queries"] == 1
    assert result["retrieval_hit_rate"] == 0.0
    assert result["avg_retrieval_precision"] == 0.0
    assert result["citation_support_rate"] is None
    assert result["hallucination_rate"] is None
    assert result["avg_input_tokens"] is None
    assert result["avg_output_tokens"] is None
    assert result["confidence_distribution"]["insufficient_evidence"] == 1
    assert result["results"][0]["retrieval_precision"] == 0.0
    assert result["results"][0]["retrieval_hit"] is False


def test_empty_benchmark_returns_zeroed_summary(monkeypatch):
    _install_verification(monkeypatch)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [])

    result = eval_benchmark.run_benchmark(_stack())

    assert result["total_queries"] == 0
    assert result["retrieval_hit_rate"] == 0.0
    assert result["avg_retrieval_precision"] == 0.0
    assert result["citation_support_rate"] is None
    assert result["hallucination_rate"] is None
    assert result["avg_latency_seconds"] == 0.0
    assert result["avg_input_tokens"] is None
    assert result["avg_output_tokens"] is None
    assert result["confidence_distribution"] == {state: 0 for state in CONFIDENCE_STATES}
    assert result["results"] == []


def test_missing_usage_leaves_token_averages_empty(monkeypatch):
    _install_verification(monkeypatch)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "missing usage", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
    ])

    result = eval_benchmark.run_benchmark(
        _stack({"missing usage": [_doc("mcp-protocol.md#1")]}, {"missing usage": {"answer": "No citation here"}})
    )

    assert result["avg_input_tokens"] is None
    assert result["avg_output_tokens"] is None
    assert result["citation_support_rate"] is None
    assert result["hallucination_rate"] is None


def test_none_usage_is_broken_input_not_a_crash(monkeypatch):
    _install_verification(monkeypatch)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "null usage", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
    ])

    result = eval_benchmark.run_benchmark(
        _stack({"null usage": [_doc("mcp-protocol.md#1")]}, {"null usage": {"answer": "No citation here", "usage": None}})
    )

    assert result["total_queries"] == 1
    assert result["avg_input_tokens"] is None
    assert result["avg_output_tokens"] is None


def test_document_without_source_counts_as_a_miss(monkeypatch):
    _install_verification(monkeypatch)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "broken document", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
    ])

    result = eval_benchmark.run_benchmark(
        _stack({"broken document": [{"content": "no source field"}]}, {"broken document": {"answer": "No citation here", "usage": {}}})
    )

    assert result["retrieval_hit_rate"] == 0.0
    assert result["avg_retrieval_precision"] == 0.0
    assert result["results"][0]["retrieval_hit"] is False


def test_hit_and_precision_cover_matches_partial_matches_and_no_answer(monkeypatch):
    _install_verification(monkeypatch)
    mcp = "data/corpus/mcp-protocol.md"
    superintendent = "data/corpus/superintendent-mcp.md"
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "both", "expected_sources": [mcp, superintendent], "group": "two_documents"},
        {"query": "miss", "expected_sources": [mcp], "group": "one_fact"},
        {"query": "none", "expected_sources": [], "group": "no_answer"},
    ])

    result = eval_benchmark.run_benchmark(_stack({
        "both": [_doc("mcp-protocol.md#1"), _doc("superintendent-mcp.md#1"), _doc("extra.md#1")],
        "miss": [_doc("superintendent-mcp.md#1")],
        "none": [_doc("extra.md#1")],
    }, default_response={"answer": "No citation here", "usage": {}}))

    assert result["retrieval_hit_rate"] == 0.5
    assert result["avg_retrieval_precision"] == 0.334
    # results come back grouped by the group field, not in BENCHMARK order
    assert [item["query"] for item in result["results"]] == ["miss", "both", "none"]
    assert [item["retrieval_hit"] for item in result["results"]] == [False, True, False]
    assert [item["retrieval_precision"] for item in result["results"]] == [0.0, 0.667, 0.0]


def test_citation_rates_use_checked_and_flagged_counts(monkeypatch):
    def verify(answer, context):
        return {
            "checked": 2,
            "supported": 1,
            "flagged": [{"claim": "one bad claim"}],
            "citations": [],
        }

    _install_verification(monkeypatch, verify_citations=verify)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "mixed citations", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
    ])

    result = eval_benchmark.run_benchmark(
        _stack({"mixed citations": [_doc("mcp-protocol.md#1")]}, {"mixed citations": {"answer": "Answer [Source: mcp-protocol.md]", "usage": {}}})
    )

    assert result["citation_support_rate"] == 0.5
    assert result["hallucination_rate"] == 0.5


def test_token_averages_ignore_missing_counts(monkeypatch):
    _install_verification(monkeypatch)
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", [
        {"query": "with tokens", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
        {"query": "without tokens", "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"},
    ])

    result = eval_benchmark.run_benchmark(_stack({
        "with tokens": [_doc("mcp-protocol.md#1")],
        "without tokens": [_doc("mcp-protocol.md#1")],
    }, {
        "with tokens": {"answer": "No citation here", "usage": {"input_tokens": 10, "output_tokens": 4}},
        "without tokens": {"answer": "No citation here", "usage": {}},
    }))

    assert result["avg_input_tokens"] == 10.0
    assert result["avg_output_tokens"] == 4.0


def test_confidence_distribution_counts_each_known_state(monkeypatch):
    _install_verification(monkeypatch)
    cases = [
        {"query": state, "expected_sources": ["data/corpus/mcp-protocol.md"], "group": "one_fact"}
        for state in CONFIDENCE_STATES
    ]
    monkeypatch.setattr(eval_benchmark, "BENCHMARK", cases)

    result = eval_benchmark.run_benchmark(_stack(
        {state: [_doc("mcp-protocol.md#1")] for state in CONFIDENCE_STATES},
        {state: {"answer": state, "usage": {}} for state in CONFIDENCE_STATES},
    ))

    assert result["confidence_distribution"] == {state: 1 for state in CONFIDENCE_STATES}
