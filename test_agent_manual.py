"""Manual smoke test for the LangGraph agent — not part of the unittest suite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import settings
from src.agent.graph import build_agent
from src.generation.claude_generator import ClaudeGenerator
from src.ingestion import CorpusLoader, SemanticChunker
from src.pipeline import bootstrap_corpus
from src.reranking import CrossEncoderReranker
from src.retrieval import HybridRetriever


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "Rank my top 3 leads for remote AI automation roles"

    loader = CorpusLoader(corpus_path=settings.corpus_path)
    chunker = SemanticChunker(chunk_size=settings.chunk_max_tokens, overlap=settings.chunk_overlap)
    retriever = HybridRetriever(top_k=max(settings.retrieval_top_k, 15))
    reranker = CrossEncoderReranker(use_cohere=bool(settings.cohere_api_key))

    state = bootstrap_corpus(loader, chunker, retriever, settings.corpus_path)
    print(f"Corpus ready: {state['documents']} documents, {state['chunks']} chunks\n")

    agent = build_agent(retriever, reranker, leads_path=settings.corpus_path / "job-hunter-leads.json")
    result = agent.invoke({"query": query, "intent": "", "retrieved": [], "answer": "", "sources": []})

    print(f"Query: {query}")
    print(f"Classified intent: {result['intent']}\n")
    print("Answer:\n")
    print(result["answer"])
    print(f"\nSources: {', '.join(result['sources'])}")


if __name__ == "__main__":
    main()
