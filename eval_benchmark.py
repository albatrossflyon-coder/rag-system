#!/usr/bin/env python3
"""Deterministic RAG quality benchmark -- no second LLM judge required.

Runs a hand-curated Q&A set through the real pipeline and reports
measurable numbers: retrieval hit rate, retrieval precision, citation support
rate, hallucination rate, confidence distribution, latency, token usage. Run
directly (`python eval_benchmark.py`, or `--retrieval-only` for a free check of the search alone) or via the `/eval/run` API endpoint
(reuses the already-indexed stack there).

The benchmark uses only public source files. Every question carries its own
group and the source file or files that retrieval must find.
"""

import re
import time
from pathlib import Path
from typing import Any, Dict, List


MCP_PROTOCOL = "data/corpus/mcp-protocol.md"
SUPERINTENDENT_MCP = "data/corpus/superintendent-mcp.md"
PUBLIC_JOBS = "data/corpus-demo/public-jobs-demo.json"

BENCHMARK: List[Dict[str, Any]] = [
    # one_fact: a single fact from a single public document.
    {"query": "What does MCP stand for?", "expected_sources": [MCP_PROTOCOL], "group": "one_fact"},
    {"query": "Which MCP transport option is described as the simplest?", "expected_sources": [MCP_PROTOCOL], "group": "one_fact"},
    {"query": "Which resource types does the MCP protocol document list?", "expected_sources": [MCP_PROTOCOL], "group": "one_fact"},
    {"query": "Which prompt types does the MCP protocol document list?", "expected_sources": [MCP_PROTOCOL], "group": "one_fact"},
    {"query": "What status value appears in the MCP server response example?", "expected_sources": [MCP_PROTOCOL], "group": "one_fact"},
    {"query": "In what programming language is the Superintendent MCP server written?", "expected_sources": [SUPERINTENDENT_MCP], "group": "one_fact"},
    {"query": "Which official Rust SDK does the Superintendent MCP server use?", "expected_sources": [SUPERINTENDENT_MCP], "group": "one_fact"},
    {"query": "Which transport does the Superintendent MCP server currently use?", "expected_sources": [SUPERINTENDENT_MCP], "group": "one_fact"},
    {"query": "Which external APIs are listed as future integration points for the Superintendent MCP server?", "expected_sources": [SUPERINTENDENT_MCP], "group": "one_fact"},
    {"query": "What command does the documentation give for a release build of the Superintendent MCP server?", "expected_sources": [SUPERINTENDENT_MCP], "group": "one_fact"},
    {"query": "Which company posted the Cabin Cleaning Agent role?", "expected_sources": [PUBLIC_JOBS], "group": "one_fact"},
    {"query": "In which location is the Sandblaster role at Tiger Calcium Services Inc. listed?", "expected_sources": [PUBLIC_JOBS], "group": "one_fact"},
    {"query": "Which company posted the Brand Protection and Marketplace Compliance Analyst role?", "expected_sources": [PUBLIC_JOBS], "group": "one_fact"},
    {"query": "Which company posted the Engineering Manager Thailand role?", "expected_sources": [PUBLIC_JOBS], "group": "one_fact"},

    # two_documents: the answer needs both listed files, and both must be found.
    {"query": "How do the MCP protocol transport options compare with the transport the Superintendent MCP server currently uses?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "Which resource types are defined in the MCP protocol document, and which of them does the Superintendent MCP server implement?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "Which prompt types are defined in the MCP protocol document, and which of them does the Superintendent MCP server implement?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "How does the request and response pattern in the MCP protocol document map to the Superintendent MCP server message loop?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "What does the MCP protocol document say MCP is, and how does the Superintendent MCP server implement it?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "Which transport does the Superintendent MCP server use now, and which future transports does the MCP protocol document mention?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "What is the Superintendent MCP server built on, and what does the MCP protocol document say MCP provides to AI models?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "What fields does the MCP protocol document specify for a resource response, and how does the Superintendent MCP server return responses?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "Which platform integrations are planned for the Superintendent MCP server, and which transport options does the MCP protocol document list?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},
    {"query": "What stage is the Superintendent MCP server at, and what does the MCP protocol document say about its current and future transports?", "expected_sources": [MCP_PROTOCOL, SUPERINTENDENT_MCP], "group": "two_documents"},

    # pay_figures: compensation figures in the public demo postings. These
    # use the salary and rate fields of the public demo postings.
    {"query": "What salary range is listed for the Outsite Business Development Representative posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What hourly rate is listed for the Workada Data Labeling Specialists posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What annual salary is listed for the STATLINX Patient Care Specialist posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What OTE range is listed for the Credit Wellness Inside Sales Contractor posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What hourly range is listed for the IAPWE Freelance Writer posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What salary range is listed for the Coalition Technologies Remote Office Assistant posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What hourly rate is listed for the TELUS Digital Content Reviewer posting?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},
    {"query": "What is the sum of the lower bounds of the two Contoso Robotics Senior Platform Engineer pay ranges?", "expected_sources": [PUBLIC_JOBS], "group": "pay_figures"},

    # no_answer: nothing in the public corpus answers these.
    {"query": "What will the weather be like tomorrow in London?", "expected_sources": [], "group": "no_answer"},
    {"query": "Who won the FIFA World Cup in 2026?", "expected_sources": [], "group": "no_answer"},
    {"query": "What is the capital of Australia?", "expected_sources": [], "group": "no_answer"},
    {"query": "How many stars are in the Milky Way?", "expected_sources": [], "group": "no_answer"},
    {"query": "What is the current stock price of Apple?", "expected_sources": [], "group": "no_answer"},
    {"query": "Who discovered penicillin and in what year?", "expected_sources": [], "group": "no_answer"},
    {"query": "What is the square root of pi?", "expected_sources": [], "group": "no_answer"},
    {"query": "What is the best movie of all time?", "expected_sources": [], "group": "no_answer"},
]


def get_benchmark_groups() -> Dict[str, List[Dict[str, Any]]]:
    """Group benchmark questions by the group field on each question."""
    groups: Dict[str, List[Dict[str, Any]]] = {
        "one_fact": [],
        "two_documents": [],
        "pay_figures": [],
        "no_answer": [],
    }
    for question in BENCHMARK:
        groups.setdefault(question["group"], []).append(question)
    return groups


def _source_matches(expected_source: str, retrieved_source: str) -> bool:
    """Match a repo-relative source path against a retrieval source string."""
    # whole file name, a "#chunk" ending is ignored: "x-mcp.md" is not "mcp.md" (card 5167)
    return Path(expected_source).name == Path(retrieved_source.split("#")[0]).name


def _retrieval_hit(expected_sources: List[str], retrieved_sources) -> bool:
    """True only when every expected source was retrieved."""
    if not expected_sources:
        return False
    return all(
        any(_source_matches(expected, source) for source in retrieved_sources)
        for expected in expected_sources
    )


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
        if not isinstance(text, str):
            continue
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
    from src.verification import assess_confidence, parse_conflicts, verify_citations

    results = []
    groups = get_benchmark_groups()

    for group, questions in groups.items():
        for case in questions:
            start = time.monotonic()
            retrieved = stack.retriever.retrieve_hybrid(case["query"])
            reranked = stack.reranker.rerank(case["query"], retrieved, top_k=settings.rerank_top_k)
            if not reranked:
                response = {"answer": "", "usage": {}}
            else:
                response = stack.generator.generate(case["query"], reranked)
            citation_check = verify_citations(response["answer"], reranked)
            conflicts = parse_conflicts(response["answer"])
            confidence = assess_confidence(response["answer"], reranked, citation_check, conflicts)
            elapsed = time.monotonic() - start

            expected_sources = case["expected_sources"]
            retrieved_sources = {doc.get("source", "") for doc in reranked}
            hit = _retrieval_hit(expected_sources, retrieved_sources)
            matching_chunks = sum(
                1
                for doc in reranked
                if any(_source_matches(expected, doc.get("source", "")) for expected in expected_sources)
            )
            usage = response.get("usage") if response.get("usage") is not None else {}

            results.append({
                "query": case["query"],
                "expected_sources": expected_sources,
                "retrieval_hit": hit,
                # precision@k: of the chunks actually retrieved, how many came from an expected document
                "retrieval_precision": round(matching_chunks / len(reranked), 3) if reranked else 0.0,
                "confidence": confidence,
                "citations_checked": citation_check["checked"],
                "citations_supported": citation_check["supported"],
                "citations_flagged": len(citation_check["flagged"]),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "latency_seconds": round(elapsed, 2),
                "group": group,
            })

    total = len(results)
    # questions with no answer in the files can not count as a missed file
    answerable = sum(1 for r in results if r["expected_sources"])
    retrieval_hits = sum(1 for r in results if r["retrieval_hit"])
    total_citations = sum(r["citations_checked"] for r in results)
    supported_citations = sum(r["citations_supported"] for r in results)
    flagged_citations = sum(r["citations_flagged"] for r in results)
    input_token_counts = [r["input_tokens"] for r in results if r["input_tokens"] is not None]
    output_token_counts = [r["output_tokens"] for r in results if r["output_tokens"] is not None]

    return {
        "total_queries": total,
        "retrieval_hit_rate": round(retrieval_hits / answerable, 3) if answerable else 0.0,
        "avg_retrieval_precision": round(sum(r["retrieval_precision"] for r in results) / answerable, 3) if answerable else 0.0,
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


def run_retrieval_only(stack) -> Dict[str, Any]:
    """Does the search find the right files? No model call, so it is free and quick."""
    from config.settings import settings

    groups: Dict[str, Dict[str, Any]] = {}
    for case in BENCHMARK:
        if not case["expected_sources"]:
            continue
        found = stack.retriever.retrieve_hybrid(case["query"])
        kept = stack.reranker.rerank(case["query"], found, top_k=settings.rerank_top_k)
        hit = _retrieval_hit(case["expected_sources"], {doc.get("source", "") for doc in kept})
        group = groups.setdefault(case["group"], {"asked": 0, "hits": 0, "missed": []})
        group["asked"] += 1
        group["hits"] += hit
        if not hit:
            group["missed"].append(case["query"])
    asked = sum(g["asked"] for g in groups.values())
    hits = sum(g["hits"] for g in groups.values())
    return {"asked": asked, "hits": hits, "hit_rate": round(hits / asked, 3) if asked else None, "groups": groups}


if __name__ == "__main__":
    import json
    import sys

    from config.settings import settings
    from src.pipeline import bootstrap_corpus, build_rag_stack

    # Both public folders: data/corpus and data/corpus-demo.
    corpus = settings.corpus_path.parent
    stack = build_rag_stack(
        corpus_path=corpus,
        top_k=settings.retrieval_top_k,
        rerank_top_k=settings.rerank_top_k,
        chunk_size=settings.chunk_max_tokens,
        chunk_overlap=settings.chunk_overlap,
        collection_name="benchmark_corpus",
        use_cohere=bool(settings.cohere_api_key),
    )
    bootstrap_corpus(stack.loader, stack.chunker, stack.retriever, corpus, stack.pipeline_state)
    run = run_retrieval_only if "--retrieval-only" in sys.argv else run_benchmark
    print(json.dumps(run(stack), indent=2))
