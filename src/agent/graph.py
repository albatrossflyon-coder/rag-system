"""LangGraph agent: routes a query through retrieval + intent-specific reasoning.

Unlike the plain /ask endpoint (single-shot RAG Q&A), this graph classifies what
the user actually wants — a grounded answer, a ranked/matched list of leads, or a
drafted cover letter — and takes a different reasoning path for each.

"rank" queries ("rank my leads", "what's my best lead") are a list-the-whole-dataset
operation, not a similarity search — a vague query like that shares almost no
vocabulary with the lead documents themselves (they contain "Company:"/"Score:",
not "rank" or "leads"), so lexical retrieval reliably misses them. For "rank", we
load the scored-leads corpus file directly instead of searching for it. "answer"
and "draft" are genuine needle-in-haystack lookups, so they still go through the
hybrid retriever + reranker.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from src.generation.claude_generator import build_guarded_context, call_claude


class AgentState(TypedDict):
    query: str
    intent: str
    retrieved: List[Dict[str, Any]]
    answer: str
    sources: List[str]


INTENT_PROMPT = """Classify the user's request into exactly one label:
- "rank" — they want leads ranked, compared, or matched against their background
- "draft" — they want a cover letter or application message drafted for a specific job
- "answer" — anything else (a general grounded question)

Reply with only the single word label, nothing else."""


def _context_block(retrieved: List[Dict[str, Any]]) -> str:
    return build_guarded_context(retrieved)


def _sources(retrieved: List[Dict[str, Any]]) -> List[str]:
    return sorted({doc.get("source", "unknown") for doc in retrieved})


def build_agent(retriever, reranker, rerank_top_k: int = 5, leads_path: Path | None = None):
    """Wire the graph to a specific (already-indexed) retriever + reranker instance.

    leads_path: path to the job-hunter-leads.json corpus file, used directly for
    "rank" queries instead of going through similarity search.
    """

    def classify_intent(state: AgentState) -> AgentState:
        label = (call_claude(INTENT_PROMPT, state["query"], max_tokens=10) or "").strip().lower()
        intent = label if label in ("rank", "draft", "answer") else "answer"
        return {**state, "intent": intent}

    def route_after_classify(state: AgentState) -> str:
        return "load_leads" if state["intent"] == "rank" else "retrieve"

    def load_leads(state: AgentState) -> AgentState:
        items: List[Dict[str, Any]] = []
        if leads_path and leads_path.exists():
            try:
                raw = json.loads(leads_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = []
            if isinstance(raw, list):
                items = [
                    {"content": item["text"], "source": leads_path.name}
                    for item in raw
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                ]
        return {**state, "retrieved": items}

    def retrieve(state: AgentState) -> AgentState:
        results = retriever.retrieve_hybrid(state["query"])
        # Drafting needs to compare across more candidates than a single grounded answer does.
        k = rerank_top_k * 2 if state["intent"] == "draft" else rerank_top_k
        reranked = reranker.rerank(state["query"], results, top_k=k)
        return {**state, "retrieved": reranked}

    def route_after_retrieve(state: AgentState) -> str:
        return state["intent"]

    def node_answer(state: AgentState) -> AgentState:
        system = (
            "Answer ONLY from the provided context. Cite sources inline as [Source: filename]. "
            "If the context lacks the answer, say so plainly. Be concise."
        )
        message = f"Context:\n{_context_block(state['retrieved'])}\n\nQuestion: {state['query']}\n\nAnswer:"
        answer = call_claude(system, message, max_tokens=700)
        return {**state, "answer": answer, "sources": _sources(state["retrieved"])}

    def node_rank(state: AgentState) -> AgentState:
        system = (
            "You are ranking job leads for the candidate described in the context against the "
            "user's request. Only rank entries that have an explicit numeric 'Score: N/100' field "
            "in the context — those are real, currently-scraped leads. If no scored leads are "
            "present, say so instead of substituting anything else. Return a ranked list: company, "
            "title, score, and a one-line reason each lead is ranked where it is."
        )
        message = f"Context:\n{_context_block(state['retrieved'])}\n\nRequest: {state['query']}\n\nRanked list:"
        answer = call_claude(system, message, max_tokens=900)
        return {**state, "answer": answer, "sources": _sources(state["retrieved"])}

    def node_draft(state: AgentState) -> AgentState:
        system = (
            "Draft a concise, specific cover letter / application message for the job lead in the "
            "context that best matches the user's request. Ground every claim in the candidate "
            "background and job details actually present in the context — do not invent employers, "
            "projects, or job details not present there."
        )
        message = f"Context:\n{_context_block(state['retrieved'])}\n\nRequest: {state['query']}\n\nDraft:"
        answer = call_claude(system, message, max_tokens=900)
        return {**state, "answer": answer, "sources": _sources(state["retrieved"])}

    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("load_leads", load_leads)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", node_answer)
    graph.add_node("rank", node_rank)
    graph.add_node("draft", node_draft)

    graph.set_entry_point("classify_intent")
    graph.add_conditional_edges(
        "classify_intent", route_after_classify, {"load_leads": "load_leads", "retrieve": "retrieve"}
    )
    graph.add_edge("load_leads", "rank")
    graph.add_conditional_edges("retrieve", route_after_retrieve, {"answer": "answer", "draft": "draft"})
    graph.add_edge("answer", END)
    graph.add_edge("rank", END)
    graph.add_edge("draft", END)

    return graph.compile()
