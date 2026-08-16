"""MCP server exposing this RAG system's Q&A, lead ranking, and drafting to Claude Code.

Wire into Claude Code's MCP config (e.g. ~/.claude.json) with:
{
  "rag-system": {
    "command": "C:\\Repos\\rag-system\\venv313\\Scripts\\python.exe",
    "args": ["C:\\Repos\\rag-system\\mcp_server.py"]
  }
}
"""

from mcp.server.fastmcp import FastMCP

from config.settings import settings
from src.agent.graph import build_agent
from src.ingestion import CorpusLoader, SemanticChunker
from src.pipeline import bootstrap_corpus
from src.reranking import CrossEncoderReranker
from src.retrieval import HybridRetriever

mcp = FastMCP("rag-system")

_loader = CorpusLoader(corpus_path=settings.corpus_path)
_chunker = SemanticChunker(chunk_size=settings.chunk_max_tokens, overlap=settings.chunk_overlap)
_retriever = HybridRetriever(top_k=max(settings.retrieval_top_k, 15), collection_name="personal_corpus")
_reranker = CrossEncoderReranker(use_cohere=bool(settings.cohere_api_key))
bootstrap_corpus(_loader, _chunker, _retriever, settings.corpus_path)
_agent = build_agent(
    _retriever, _reranker, rerank_top_k=settings.rerank_top_k,
    leads_path=settings.corpus_path / "job-hunter-leads.json",
)


@mcp.tool()
def ask_job_leads(query: str) -> str:
    """Ask a grounded question, rank job leads, or draft a cover letter using Chris's
    live-scraped job-hunter leads and career context corpus. Handles general questions
    ("what's my target salary range?"), ranking requests ("rank my top leads"), and
    cover letter drafting ("draft a cover letter for the Anthropic role") — the intent
    is classified automatically."""
    result = _agent.invoke({"query": query, "intent": "", "retrieved": [], "answer": "", "sources": []})
    sources = ", ".join(result["sources"])
    return f"{result['answer']}\n\n[intent: {result['intent']} | sources: {sources}]"


if __name__ == "__main__":
    mcp.run()
