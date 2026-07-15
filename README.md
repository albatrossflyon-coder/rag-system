<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:1E3A5F,100:3FA796&height=250&section=header&text=AI%20Job-Hunter%20Copilot&fontSize=65&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=Grounded%20RAG%20%2B%20a%20LangGraph%20agent%20over%20a%20live%20job-search%20corpus&descAlignY=58&descSize=18&descColor=ffffff" alt="AI Job-Hunter Copilot" width="100%"/>
</p>

A grounded retrieval-augmented generation system that started as a general-purpose RAG pipeline and grew into a real agent: it answers questions, ranks live-scraped job leads, and drafts cover letters — all sourced only from a private corpus, with citations, never invented.

---

## Architecture

```
Query
  → Intent classification (LangGraph agent: answer / rank / draft)
  → answer/draft: Hybrid Retrieval (BM25-style sparse + local TF-IDF dense, RRF fusion)
                  → Reranking (Cohere API, or a local relevance-heuristic fallback)
  → rank: loads the scored-leads corpus directly (a vague query like
          "rank my leads" shares almost no vocabulary with the lead
          documents, so similarity search reliably misses it)
  → Claude generation, grounded strictly to retrieved context
  → Answer + source citations
```

**No LangChain, no vector database.** Retrieval is pure Python — BM25-style scoring and TF-IDF cosine similarity, fused with Reciprocal Rank Fusion — no Chroma or Pinecone required to run it (Pinecone is a documented but unimplemented option). Generation is a dependency-free `urllib` call straight to the Anthropic Messages API. The one real framework dependency is **LangGraph**, used for the agent's intent-routing state machine.

## Why hybrid retrieval, and why a real agent instead of one Q&A endpoint

Stock LLMs hallucinate on private data. This system grounds every answer in retrieved source passages and cites them — but the more interesting problem it solves is that **not every query is a similarity search**. "Rank my top 3 leads" shares almost no vocabulary with lead documents (which contain `Company:` / `Score: 87/100`, not the word "rank"), so lexical or dense retrieval alone reliably misses it. The LangGraph agent classifies intent first and takes a different path for `rank` (load the scored-leads corpus directly) versus `answer`/`draft` (real retrieval + reranking) — a real bug this caught and fixed, not a theoretical design choice.

## Features

- **Hybrid retrieval** — BM25-style sparse scoring + TF-IDF dense cosine similarity, fused via RRF, indexed fresh from a local markdown/JSON corpus on startup (no persistent vector DB to manage)
- **LangGraph agent** — classifies each query as `answer`, `rank`, or `draft` and routes accordingly, rather than forcing every request through one generic RAG path
- **Cover letter drafting** — grounds every claim in the actual candidate background and job details present in the retrieved context; explicitly instructed not to invent employers or details
- **Lead ranking** — only ranks entries with a real, explicit `Score: N/100` field from live-scraped leads, refusing to substitute anything else if none are present
- **MCP server** (`mcp_server.py`) — exposes the whole agent as a single `ask_job_leads` tool directly inside Claude Code
- **Ragas evaluation** (optional) — faithfulness ≥ 0.75, answer relevancy ≥ 0.80, scored before an answer is trusted
- **Next.js chat frontend** — `/chat` endpoint wired to a real UI, not just a curl-only API

## Quick Start

```bash
git clone https://github.com/albatrossflyon-coder/rag-system
cd rag-system
python -m venv venv313
venv313\Scripts\activate      # Windows; source venv313/bin/activate elsewhere
pip install -r requirements.txt
cp .env.example .env           # Add ANTHROPIC_API_KEY at minimum
```

Drop markdown/JSON documents into `data/corpus/`, then:

```bash
# Start the API server (also powers the MCP server + Next.js frontend)
cd api && python main.py

# Ask a grounded question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What does the contract say about payment terms?"}'

# Agent-routed chat (answer / rank / draft, auto-classified)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "rank my top 3 leads"}'

# Query without the server (local pipeline)
python query_local.py "What is MCP?" --answer

# Frontend
cd frontend && npm install && npm run dev
```

## Configuration

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Claude generation + intent classification |
| `COHERE_API_KEY` | No | Cohere reranking (falls back to a local relevance heuristic) |
| `PINECONE_API_KEY` | No | Documented, not currently wired — local BM25+TF-IDF retrieval is what actually runs |
| `RETRIEVAL_TOP_K` / `RERANK_TOP_K` | No | Defaults: 5 / 3 |
| `CHUNK_MAX_TOKENS` / `CHUNK_OVERLAP` | No | Defaults: 1024 / 100 |

## Project Structure

```
rag-system/
├── api/main.py              # FastAPI — /ask, /chat, /health, /metrics
├── mcp_server.py             # ask_job_leads MCP tool for Claude Code
├── ingest_job_hunter_leads.py # Pulls live scored leads from job-hunter into the corpus
├── src/
│   ├── agent/graph.py        # LangGraph intent router: answer / rank / draft
│   ├── retrieval/            # BM25 + TF-IDF hybrid search (RRF)
│   ├── reranking/            # Cohere or local heuristic reranking
│   ├── generation/           # Direct Anthropic API calls, grounded + cited
│   ├── ingestion/             # Document loading + semantic chunking
│   └── evaluation/            # Ragas faithfulness + relevance scoring
├── frontend/                  # Next.js chat UI
├── data/corpus/                # Source documents (markdown/JSON)
└── query_local.py              # CLI query tool, no server needed
```

## Author

[Chris Brown](https://albatrossai.online)  
[Portfolio](https://chrisbrown-dev.vercel.app)
