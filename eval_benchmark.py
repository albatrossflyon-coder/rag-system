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

import re
import time
from pathlib import Path
from typing import Any, Dict, List

BENCHMARK: List[Dict[str, str]] = [
    {"query": "What resume personas does job-hunter use?", "expected_source": "job-hunter.md"},
    {"query": "What does career-ops do?", "expected_source": "career-ops.md"},
    {"query": "What is Albatross AI?", "expected_source": "albatross-ai-business-context.md"},
    {"query": "What is the Model Context Protocol?", "expected_source": "mcp-protocol.md"},
    {"query": "What is Chris's technical background?", "expected_source": "chris-background-and-skills.md"},
]


# Finance-vertical proof (ROADMAP item 2): one clearly-labeled made-up company report
# with a real 3-year, 6-line table in the public demo corpus, plus 8 questions whose
# answers are table cells or simple sums. Kept as its own benchmark list because the
# general BENCHMARK above runs end to end through a live generator, while this one is
# deliberately retrieval-only: a table question should be answerable from the right row,
# with no paid model call needed to prove the row was found.
FINANCE_SAMPLE_SOURCE = "finance-annual-report-sample.md"
FINANCE_SAMPLE_FICTION_MARKERS = ("MADE-UP", "fictional")
FINANCE_TABLE_HEADER = ["Line item", "FY2023", "FY2024", "FY2025"]
FINANCE_TABLE_ROWS = [
    "Revenue",
    "Cost of revenue",
    "Gross profit",
    "Operating expenses",
    "Operating income",
    "Net income",
]

FINANCE_TABLE_BENCHMARK: List[Dict[str, Any]] = [
    {"query": "What was Revenue in FY2025?", "row": "Revenue", "years": ["FY2025"], "kind": "cell", "expected": 145.2},
    {"query": "What was Net income in FY2023?", "row": "Net income", "years": ["FY2023"], "kind": "cell", "expected": 20.3},
    {"query": "What were Operating expenses in FY2024?", "row": "Operating expenses", "years": ["FY2024"], "kind": "cell", "expected": 49.5},
    {"query": "What was Cost of revenue in FY2025?", "row": "Cost of revenue", "years": ["FY2025"], "kind": "cell", "expected": 58.1},
    {"query": "What is Gross profit for FY2023 plus FY2024?", "row": "Gross profit", "years": ["FY2023", "FY2024"], "kind": "sum", "expected": 151.2},
    {"query": "What is Operating income for FY2024 plus FY2025?", "row": "Operating income", "years": ["FY2024", "FY2025"], "kind": "sum", "expected": 63.8},
    {"query": "What is Net income summed across all three years?", "row": "Net income", "years": ["FY2023", "FY2024", "FY2025"], "kind": "sum", "expected": 68.2},
    {"query": "What is Cost of revenue for FY2023 plus FY2024?", "row": "Cost of revenue", "years": ["FY2023", "FY2024"], "kind": "sum", "expected": 100.8},
]


def load_finance_sample(corpus_path) -> str:
    """Read the made-up finance report from a corpus directory."""
    sample_path = Path(corpus_path) / FINANCE_SAMPLE_SOURCE
    if not sample_path.exists():
        raise FileNotFoundError(f"Finance sample not found: {sample_path}")
    return sample_path.read_text(encoding="utf-8")


def is_finance_sample_marked_made_up(text: str) -> bool:
    """True only when the document labels itself made up in every expected way."""
    lowered = text.lower()
    return all(marker.lower() in lowered for marker in FINANCE_SAMPLE_FICTION_MARKERS)


def parse_markdown_table(text: str):
    """Return (header, rows) for the first markdown table in text.

    rows maps the first cell (the line item) to the remaining cells, so a
    question can address a row by name and a year by column header.
    """
    header: List[str] = []
    rows: Dict[str, List[str]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not header:
            header = cells
            continue
        if all(cell and set(cell) <= {"-", ":"} for cell in cells):
            continue
        rows[cells[0]] = cells[1:]
    return header, rows


def table_question_answer(question: Dict[str, Any], header: List[str], rows: Dict[str, List[str]]) -> float:
    """Answer one benchmark question directly from parsed table cells."""
    values = rows[question["row"]]
    numbers = [float(values[header.index(year) - 1]) for year in question["years"]]
    return numbers[0] if question["kind"] == "cell" else round(sum(numbers), 2)


_QUERY_TERM_RE = re.compile(r"[a-z0-9]+")
_QUERY_STOPWORDS = {
    "a", "across", "all", "an", "and", "for", "in", "is", "of", "plus",
    "summed", "the", "three", "to", "was", "were", "what", "years",
}


def _row_match_score(query_lower: str, query_terms: set, label: str):
    """Sort key for how well a table row label matches a question."""
    label_terms = set(_QUERY_TERM_RE.findall(label.lower()))
    exact = 1 if label.lower() in query_lower else 0
    return (exact, len(query_terms & label_terms), len(label), label)


def best_table_row(query: str, texts: List[str]) -> str:
    """Best-matching row label across every table chunk of one document.

    A long table can be split across chunks, and a continuation chunk has no
    header -- its first cell looks like a row label even though it is a value
    from the previous row. Scoring every label from every chunk together, then
    taking the single best match, avoids trusting chunk order.
    """
    query_lower = query.lower()
    query_terms = set(_QUERY_TERM_RE.findall(query_lower)) - _QUERY_STOPWORDS
    labels = set()
    for text in texts:
        _, rows = parse_markdown_table(text)
        labels.update(rows)
    if not labels:
        return ""
    return max(labels, key=lambda label: _row_match_score(query_lower, query_terms, label))


def run_finance_benchmark(retrieve) -> Dict[str, Any]:
    """Run the 8 table questions through a retrieval callable, no generator involved.

    retrieve(query) returns ranked document dicts with "source" and "content".
    A question counts as a hit only when the finance report is retrieved and its
    expected row is the best-matching row across that report's retrieved chunks.
    This proves row location in the flattened table, not that a model can do
    arithmetic over it -- the cell/sum answers are checked separately against
    the parsed table.
    """
    results = []
    for case in FINANCE_TABLE_BENCHMARK:
        documents = retrieve(case["query"])
        finance_documents = [doc for doc in documents if doc.get("source") == FINANCE_SAMPLE_SOURCE]
        finance_texts = [document.get("content", "") for document in finance_documents]
        top_row = best_table_row(case["query"], finance_texts)
        results.append({
            "query": case["query"],
            "expected_row": case["row"],
            "expected_answer": case["expected"],
            "source_retrieved": bool(finance_documents),
            "row_retrieved": top_row == case["row"],
            "top_row": top_row or None,
        })

    total = len(results)
    return {
        "total_queries": total,
        "source_hit_rate": round(sum(1 for result in results if result["source_retrieved"]) / total, 3),
        "row_hit_rate": round(sum(1 for result in results if result["row_retrieved"]) / total, 3),
        "results": results,
    }


def run_benchmark(stack) -> Dict[str, Any]:
    """Run the benchmark against a built RagStack (e.g. api.main.personal)."""
    from config.settings import settings
    # Imported here, not at module level: these pull in the embedding/vector stack,
    # and the finance table benchmark above is deliberately runnable without it.
    from src.verification import assess_confidence, parse_conflicts, verify_citations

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
