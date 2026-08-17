#!/usr/bin/env python3
"""Deterministic RAG quality benchmark -- no second LLM judge required.

Runs a small hand-curated Q&A set through the real pipeline and reports
measurable numbers: retrieval hit rate, retrieval precision, citation support
rate, hallucination rate, confidence distribution, latency, token usage. Run
directly (`python eval_benchmark.py`) or via the `/eval/run` API endpoint
(reuses the already-indexed personal stack there).

ponytail: a real LLM-judge benchmark (Ragas, already vendored in
src/evaluation/ragas_evaluator.py but unwired) would score answer quality
more richly, but needs its own working judge LLM -- another point of
failure this project has already hit once tonight (a dead Anthropic key).
This benchmark's numbers are narrower but don't depend on a second AI call
to produce them.
"""

import time
from typing import Any, Dict, List

from src.verification import assess_confidence, parse_conflicts, verify_citations

BENCHMARK: List[Dict[str, str]] = [
    {"query": "What resume personas does job-hunter use?", "expected_source": "job-hunter.md"},
    {"query": "What does career-ops do?", "expected_source": "career-ops.md"},
    {"query": "What is Albatross AI?", "expected_source": "albatross-ai-business-context.md"},
    {"query": "What is the Model Context Protocol?", "expected_source": "mcp-protocol.md"},
    {"query": "What is Chris's technical background?", "expected_source": "chris-background-and-skills.md"},
]


def run_benchmark(stack) -> Dict[str, Any]:
    """Run the benchmark against a built RagStack (e.g. api.main.personal)."""
    from config.settings import settings

    results = []
    for case in BENCHMARK:
        start = time.monotonic()
        retrieved = stack.retriever.retrieve_hybrid(case["query"])
        reranked = stack.reranker.rerank(case["query"], retrieved, top_k=settings.rerank_top_k)
        response = stack.generator.generate(case["query"], reranked)
        citation_check = verify_citations(response["answer"], reranked)
        conflicts = parse_conflicts(response["answer"])
        confidence = assess_confidence(response["answer"], reranked, citation_check, conflicts)
        elapsed = time.monotonic() - start

        retrieved_sources = {doc.get("source", "") for doc in reranked}
        hit = any(case["expected_source"] in source for source in retrieved_sources)
        matching_chunks = sum(1 for doc in reranked if case["expected_source"] in doc.get("source", ""))
        usage = response.get("usage", {})

        results.append({
            "query": case["query"],
            "expected_source": case["expected_source"],
            "retrieval_hit": hit,
            # precision@k: of the chunks actually retrieved, how many were from the expected
            # doc. Distinct from retrieval_hit (which only asks "was it found at all") -- a
            # query that buries 1 relevant chunk among k-1 irrelevant ones still "hits" but
            # scores low here.
            "retrieval_precision": round(matching_chunks / len(reranked), 3) if reranked else 0.0,
            "confidence": confidence,
            "citations_checked": citation_check["checked"],
            "citations_supported": citation_check["supported"],
            "citations_flagged": len(citation_check["flagged"]),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "latency_seconds": round(elapsed, 2),
        })

    total = len(results)
    retrieval_hits = sum(1 for r in results if r["retrieval_hit"])
    total_citations = sum(r["citations_checked"] for r in results)
    supported_citations = sum(r["citations_supported"] for r in results)
    flagged_citations = sum(r["citations_flagged"] for r in results)
    input_token_counts = [r["input_tokens"] for r in results if r["input_tokens"] is not None]
    output_token_counts = [r["output_tokens"] for r in results if r["output_tokens"] is not None]

    return {
        "total_queries": total,
        "retrieval_hit_rate": round(retrieval_hits / total, 3) if total else 0.0,
        "avg_retrieval_precision": round(sum(r["retrieval_precision"] for r in results) / total, 3) if total else 0.0,
        "citation_support_rate": round(supported_citations / total_citations, 3) if total_citations else None,
        # A flagged citation (cited but not semantically supported) is the closest cheap proxy
        # this benchmark has for hallucination, without a second LLM judge call.
        "hallucination_rate": round(flagged_citations / total_citations, 3) if total_citations else None,
        "avg_latency_seconds": round(sum(r["latency_seconds"] for r in results) / total, 2) if total else 0.0,
        "avg_input_tokens": round(sum(input_token_counts) / len(input_token_counts), 1) if input_token_counts else None,
        "avg_output_tokens": round(sum(output_token_counts) / len(output_token_counts), 1) if output_token_counts else None,
        "confidence_distribution": {
            state: sum(1 for r in results if r["confidence"] == state)
            for state in (
                "high_confidence",
                "medium_confidence",
                "insufficient_evidence",
                "conflicting_evidence",
                "stale_evidence",
            )
        },
        "results": results,
    }


if __name__ == "__main__":
    import json

    from config.settings import settings
    from src.pipeline import bootstrap_corpus, build_rag_stack

    stack = build_rag_stack(
        corpus_path=settings.corpus_path,
        top_k=settings.retrieval_top_k,
        rerank_top_k=settings.rerank_top_k,
        chunk_size=settings.chunk_max_tokens,
        chunk_overlap=settings.chunk_overlap,
        collection_name="personal_corpus",
        use_cohere=bool(settings.cohere_api_key),
    )
    bootstrap_corpus(stack.loader, stack.chunker, stack.retriever, settings.corpus_path, stack.pipeline_state)
    print(json.dumps(run_benchmark(stack), indent=2))
