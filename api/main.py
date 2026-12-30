"""FastAPI RAG endpoint."""

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import sys
import os
import logging
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.pipeline import build_rag_stack, bootstrap_corpus as bootstrap_local_corpus
from src.ask_log import logged
from src.answer_cache import ANSWER_CACHE, as_cached, cached_call, is_unknown_reply
from src.router import route_query
from src.verification import verify_citations, assess_confidence, parse_conflicts, decide_action, build_clarifying_question
from config.settings import settings

# Personal stack: Chris's real corpus (data/corpus/) -- /ask and /chat.
# Skipped entirely (not just left unbootstrapped) in public deployments: constructing
# it loads a second copy of the embedding model into memory for a stack whose routes
# are already 404-gated below and can never be reached, which is real memory a
# resource-constrained public instance can't spare. `build_agent` is imported lazily
# here too -- it pulls in langgraph (+ its checkpoint/prebuilt/sdk packages) at import
# time regardless of whether it's ever called, so a top-level import would have loaded
# all of that into a public instance's memory anyway.
if settings.public_deployment:
    personal = None
    agent = None
else:
    from src.agent.graph import build_agent

    personal = build_rag_stack(
        corpus_path=settings.corpus_path,
        top_k=max(settings.retrieval_top_k, 15),  # agent (rank/draft) needs a wider candidate pool than plain /ask
        rerank_top_k=settings.rerank_top_k,
        chunk_size=settings.chunk_max_tokens,
        chunk_overlap=settings.chunk_overlap,
        collection_name="personal_corpus",
        use_cohere=bool(settings.cohere_api_key),
        use_pinecone=settings.deployment_env == "production",
        active_focus_topics=[topic.strip() for topic in settings.active_focus_topics.split(",") if topic.strip()],
        feedback_store_path=settings.corpus_path.parent / ".retrieval_feedback.json",
        rag_router_enabled=settings.rag_router_enabled,
    )
    agent = build_agent(
        personal.retriever,
        personal.reranker,
        rerank_top_k=settings.rerank_top_k,
        leads_path=settings.corpus_path / "job-hunter-leads.json",
    )

# Demo stack: real public job postings only (data/corpus-demo/), completely separate
# in-memory state from `personal` above -- /demo/ask can never see personal data.
demo = build_rag_stack(
    corpus_path=settings.demo_corpus_path,
    top_k=settings.retrieval_top_k,
    rerank_top_k=settings.rerank_top_k,
    chunk_size=settings.chunk_max_tokens,
    chunk_overlap=settings.chunk_overlap,
    collection_name="demo_corpus",
    use_cohere=bool(settings.cohere_api_key),
    rag_router_enabled=settings.rag_router_enabled,
)

app = FastAPI(title="RAG System", version="0.1.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str = Field(max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)

class CitationRecord(BaseModel):
    claim: str
    source: str
    exists: bool
    supported: bool
    similarity: Optional[float] = None
    stale: bool = False
    heading: Optional[str] = None
    page_number: Optional[int] = None

class CitationCheck(BaseModel):
    checked: int
    supported: int
    flagged: List[CitationRecord] = []
    citations: List[CitationRecord]

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: str
    citation_check: CitationCheck
    retrieval_retried: bool = False
    conflicts: List[str] = []
    action: str = "answer"
    clarifying_question: Optional[str] = None
    # Router details: the question kind and which search steps actually ran.
    question_kind: str = "general"
    steps_run: List[str] = []
    # True when this answer was served from the in-memory answer cache.
    cached: bool = False

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    intent: str


@app.on_event("startup")
async def startup_event():
    # Public deployments never load Chris's personal corpus into memory at all --
    # not just a route-level check, so there's nothing to leak even if a route's
    # gate below were ever bypassed by a bug.
    if not settings.public_deployment:
        bootstrap_local_corpus(personal.loader, personal.chunker, personal.retriever, settings.corpus_path, personal.pipeline_state)
    bootstrap_local_corpus(demo.loader, demo.chunker, demo.retriever, settings.demo_corpus_path, demo.pipeline_state)


def _generate_and_check(stack, query: str, reranked: list):
    response = stack.generator.generate(query, reranked)
    citation_check = verify_citations(response["answer"], reranked)
    conflicts = parse_conflicts(response["answer"])
    confidence = assess_confidence(response["answer"], reranked, citation_check, conflicts)
    return response, citation_check, confidence, conflicts


# Each answer needs memory for its own embedding run, and the public server has 2 GB.
_ANSWERS_AT_ONCE = threading.BoundedSemaphore(4)


def _ask(stack, query: str, top_k: Optional[int]) -> QueryResponse:
    with _ANSWERS_AT_ONCE:
        return logged("demo" if stack is demo else "personal", query, lambda: _answer(stack, query, top_k),
                      keep_words=settings.log_question_text)


def _answer(stack, query: str, top_k: Optional[int]) -> QueryResponse:
    if not stack.pipeline_state["ready"]:
        raise HTTPException(status_code=503, detail="Corpus not yet indexed.")

    router_enabled = stack.pipeline_state.get("rag_router_enabled", False)
    routing = route_query(query, router_enabled=router_enabled)
    question_kind = routing["question_kind"]
    steps_to_run = routing["steps_to_run"]

    effective_top_k = top_k or settings.rerank_top_k

    # A greeting needs no corpus search and no generation.
    if "retrieve" not in steps_to_run:
        return QueryResponse(
            answer="Hi. Ask me a question about the corpus and I will look it up.",
            sources=[],
            confidence="high",
            citation_check=CitationCheck(checked=0, supported=0, citations=[]),
            action="answer",
            question_kind=question_kind,
            steps_run=[],
        )

    def produce() -> QueryResponse:
        results = stack.retriever.retrieve_hybrid(query)
        steps_run = ["retrieve"]
        if "rerank" in steps_to_run:
            reranked = stack.reranker.rerank(query, results, top_k=effective_top_k)
            steps_run.append("rerank")
        else:
            reranked = results[:effective_top_k]

        # If no results found, return "I don't know" instead of raising ValueError
        if not reranked:
            return QueryResponse(
                answer="I don't have information on this in the provided context.",
                sources=[],
                confidence="insufficient_evidence",
                citation_check=CitationCheck(checked=0, supported=0, citations=[]),
                action="answer",
                question_kind=question_kind,
                steps_run=steps_run,
            )

        response, citation_check, confidence, conflicts = _generate_and_check(stack, query, reranked)
        steps_run.append("generate")

        # Sufficiency retry: the first pass found the evidence lacking, so widen the
        # retrieval window once (not a query rewrite -- no second LLM call needed for
        # this) and try again. `retried` reports whether a retry was ATTEMPTED, not
        # whether it succeeded -- the final `confidence` field already tells the
        # caller that. A silently-attempted-but-failed retry would be exactly the
        # kind of hidden behavior this whole project is trying not to have.
        retried = False
        context_used = reranked
        if confidence == "insufficient_evidence":
            retried = True
            wider_results = stack.retriever.retrieve_hybrid(query, top_k=stack.retriever.top_k * 3)
            wider_reranked = stack.reranker.rerank(query, wider_results, top_k=effective_top_k * 2)
            context_used = wider_reranked  # the more complete search attempt either way
            # An empty wider search has nothing to generate from either: keep the
            # first pass's honest refusal rather than calling the generator with none.
            if not wider_reranked:
                wider_confidence = "insufficient_evidence"
            else:
                wider_response, wider_citation_check, wider_confidence, wider_conflicts = _generate_and_check(stack, query, wider_reranked)
            if wider_confidence != "insufficient_evidence":
                response, citation_check, confidence, conflicts = wider_response, wider_citation_check, wider_confidence, wider_conflicts
                # Learning from failed searches: the first pass genuinely missed, the wider one
                # found it -- remember which source(s) actually answered so a similar future
                # query can be boosted toward them directly instead of needing its own retry.
                if stack.retriever.feedback_store:
                    stack.retriever.feedback_store.record_resolution(query, wider_response["sources"])

        # The knowledge-state agent's decision: act on the confidence state instead of just
        # reporting it. Only "still insufficient after a genuine widened retry" changes behavior --
        # everything else answers as before, just with an explicit action label.
        action = decide_action(confidence, retried)
        clarifying_question = build_clarifying_question(context_used) if action == "clarify" else None

        return QueryResponse(
            answer=response["answer"],
            sources=response["sources"],
            confidence=confidence,
            citation_check=citation_check,
            conflicts=conflicts,
            action=action,
            clarifying_question=clarifying_question,
            retrieval_retried=retried,
            question_kind=question_kind,
            steps_run=steps_run,
        )

    # The key is the corpus, the evened-out question and the ingest mark. The mark
    # changes when that corpus is ingested again, so a pre-ingest answer is never
    # served after new documents arrive. Private and public corpora have different
    # names, so they never share an entry. A producer that raises stores nothing,
    # and an honest "I do not know" answer is not kept either.
    result, cached = cached_call(
        ANSWER_CACHE,
        stack.pipeline_state.get("corpus", "unknown"),
        query,
        (stack.pipeline_state.get("corpus_mark", 0), effective_top_k),  # another top_k is another search
        produce,
        keep=lambda answer: answer.confidence != "insufficient_evidence" and not is_unknown_reply(answer.answer),
    )
    return as_cached(result) if cached else result

@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    """Ask a question against Chris's real corpus; return grounded answer + sources."""
    if settings.public_deployment:
        raise HTTPException(status_code=404, detail="Not found")
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    try:
        return await run_in_threadpool(_ask, personal, request.query, request.top_k)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Unexpected error in /ask")
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")


@app.post("/demo/ask", response_model=QueryResponse)
async def demo_ask(request: QueryRequest):
    """Public demo endpoint: same RAG pipeline, but only ever sees real public job postings, never personal data."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    try:
        return await run_in_threadpool(_ask, demo, request.query, request.top_k)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logging.exception("Unexpected error in /demo/ask")
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: QueryRequest):
    """Agentic endpoint: classifies intent (answer/rank/draft) and reasons accordingly."""
    if settings.public_deployment:
        raise HTTPException(status_code=404, detail="Not found")
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    try:
        if not personal.pipeline_state["ready"]:
            raise HTTPException(status_code=503, detail="Corpus not yet indexed.")

        result = await run_in_threadpool(
            agent.invoke,
            {"query": request.query, "intent": "", "retrieved": [], "answer": "", "sources": []}
        )
        return ChatResponse(answer=result["answer"], sources=result["sources"], intent=result["intent"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Unexpected error in /chat")
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")

@app.get("/health")
async def health():
    """Health check."""
    def state_of(stack):
        state = getattr(stack, "pipeline_state", None)
        return state if isinstance(state, dict) else {}

    def count(state, key):
        value = state.get(key, 0)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    demo_state = state_of(demo)
    demo_ready = demo_state.get("ready") is True
    if settings.public_deployment:
        personal_ready = True
    else:
        personal_state = state_of(personal)
        personal_ready = personal_state.get("ready") is True

    response = {
        "status": "ok" if personal_ready and demo_ready else "initializing",
        "demo": {
            "documents": count(demo_state, "documents"),
            "chunks": count(demo_state, "chunks"),
        },
    }
    if not settings.public_deployment:
        response["personal"] = {
            "documents": count(personal_state, "documents"),
            "chunks": count(personal_state, "chunks"),
        }
    return response

@app.get("/eval/run")
async def eval_run():
    """Run the deterministic benchmark against the personal corpus and return real, measured metrics."""
    if settings.public_deployment:
        raise HTTPException(status_code=404, detail="Not found")
    pipeline_state = getattr(personal, "pipeline_state", None) or {}
    if not pipeline_state.get("ready"):
        raise HTTPException(status_code=503, detail="Corpus not yet indexed.")
    from eval_benchmark import run_benchmark
    return await run_in_threadpool(run_benchmark, personal)

@app.get("/metrics")
async def metrics():
    """Return evaluation metrics."""
    if settings.public_deployment:
        raise HTTPException(status_code=404, detail="Not found")
    return {
        "faithfulness_threshold": settings.eval_threshold_faithfulness,
        "relevance_threshold": settings.eval_threshold_relevance,
        "deployment_env": settings.deployment_env,
        "documents": personal.pipeline_state["documents"],
        "chunks": personal.pipeline_state["chunks"],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=settings.api_port)
