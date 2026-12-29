from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional


class RagStack(NamedTuple):
    """A fully independent set of RAG components pointed at one corpus.

    Two separate RagStacks (personal vs. public demo) never share state --
    the demo one can only ever see the corpus it was built with.
    """

    loader: Any
    chunker: Any
    retriever: Any
    reranker: Any
    generator: Any
    pipeline_state: Dict[str, Any]


def build_rag_stack(corpus_path: Path, top_k: int, rerank_top_k: int, chunk_size: int, chunk_overlap: int,
                     collection_name: str, use_cohere: bool = False, use_pinecone: bool = False,
                     active_focus_topics: Optional[List[str]] = None,
                     feedback_store_path: Optional[Path] = None,
                     rag_router_enabled: bool = False) -> RagStack:
    """Build one independent loader/chunker/retriever/reranker/generator set for a given corpus.

    collection_name must be unique per stack -- two stacks sharing a Chroma
    collection name will delete/recreate each other's vector index on startup.

    active_focus_topics personalizes ranking toward whatever the caller currently cares about --
    omit it (or pass None) for a stack that shouldn't be personalized, e.g. the public demo.

    feedback_store_path, if given, builds a FeedbackStore backing learning-from-failed-searches
    for this stack. Omit for a stack that shouldn't accumulate cross-session state, e.g. the
    public demo (anonymous one-off visitors, no reason to persist or share learned state).

    rag_router_enabled turns on the rule-based RAG router, which classifies each
    question and runs only the search steps that kind needs. Off by default.
    """
    from src.ingestion import CorpusLoader, SemanticChunker
    from src.reranking import CrossEncoderReranker
    from src.retrieval import FeedbackStore, HybridRetriever
    from src.generation import ClaudeGenerator

    loader = CorpusLoader(corpus_path=corpus_path)
    chunker = SemanticChunker(chunk_size=chunk_size, overlap=chunk_overlap)
    feedback_store = FeedbackStore(feedback_store_path) if feedback_store_path else None
    retriever = HybridRetriever(
        top_k=top_k, use_pinecone=use_pinecone, collection_name=collection_name,
        active_focus_topics=active_focus_topics, feedback_store=feedback_store,
    )
    reranker = CrossEncoderReranker(use_cohere=use_cohere)
    generator = ClaudeGenerator()
    state = new_pipeline_state()
    state["corpus"] = collection_name
    state["rag_router_enabled"] = rag_router_enabled
    return RagStack(loader, chunker, retriever, reranker, generator, state)


def new_pipeline_state() -> Dict[str, Any]:
    return {
        "ready": False,
        "documents": 0,
        "chunks": 0,
        "sources": [],
        # Bumped by bootstrap_corpus: an answer cache keyed on it can never
        # serve an answer from before the corpus was ingested again.
        "corpus_mark": 0,
        "rag_router_enabled": False,
    }


def bootstrap_corpus(loader, chunker, retriever, corpus_path: Path, state: Dict[str, Any] | None = None) -> Dict[str, Any]:
    docs = loader.load_all()
    if not docs:
        raise RuntimeError(f"No corpus documents were found in '{corpus_path}'.")

    chunks = chunker.chunk_documents(docs)
    if not chunks:
        raise RuntimeError("Corpus loaded successfully but produced no chunks.")

    retriever.index_documents(chunks)

    if state is None:
        # Use a module-level counter so corpus_mark increments across calls
        # even when state is not explicitly passed by the caller.
        if not hasattr(bootstrap_corpus, "_corpus_mark_counter"):
            bootstrap_corpus._corpus_mark_counter = 0
        bootstrap_corpus._corpus_mark_counter += 1
        state = {"corpus_mark": bootstrap_corpus._corpus_mark_counter}
    else:
        state["corpus_mark"] = state.get("corpus_mark", 0) + 1

    state["ready"] = True
    state["documents"] = len(docs)
    state["chunks"] = len(chunks)
    state["sources"] = sorted({doc["source"] for doc in docs})
    return state
